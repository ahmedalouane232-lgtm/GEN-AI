"""
Natural Language Inference (NLI) wrapper for semantic clustering and entailment hierarchy.

Uses a local MNLI sequence-classification model (default: `microsoft/deberta-large-mnli`)
to compute the pairwise entailment matrix E over unique sampled answers.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.evse import CONTRADICTION, ENTAILMENT, NEUTRAL

logger = logging.getLogger(__name__)


class DebertaNLIModel:
    """
    Local NLI model computing directional semantic entailment between short LLM answers.
    Dynamically resolves label indices from `model.config.id2label` so any MNLI checkpoint works.
    """

    def __init__(
        self,
        model_name: str = "microsoft/deberta-large-mnli",
        device: Optional[str] = None,
        condition_on_question: bool = True,
    ) -> None:
        self.model_name = model_name
        self.condition_on_question = condition_on_question
        self._cache: Dict[Tuple[str, str], Tuple[int, float]] = {}

        requested_device = device or os.getenv("NLI_DEVICE", "auto").strip().lower()
        if requested_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = requested_device

        logger.info("Loading NLI model '%s' on device '%s'...", model_name, self.device)
        torch.set_num_threads(min(4, os.cpu_count() or 2))

        from pathlib import Path

        cache_slug = model_name.replace("/", "__").replace(":", "_")
        local_pt_dir = (
            Path(__file__).resolve().parent.parent / ".hf_cache" / f"{cache_slug}_bf16_pt"
        )
        weights_pt_file = local_pt_dir / "weights_bf16.pt"
        target_dtype = torch.float16 if self.device == "cuda" else torch.bfloat16

        if not weights_pt_file.exists():
            # One-time conversion to non-mmap bfloat16 state_dict to avoid Windows os error 1455
            try:
                local_pt_dir.mkdir(parents=True, exist_ok=True)
                tmp_tok = AutoTokenizer.from_pretrained(model_name)
                tmp_mod = AutoModelForSequenceClassification.from_pretrained(
                    model_name, dtype=torch.bfloat16
                )
                tmp_tok.save_pretrained(str(local_pt_dir))
                tmp_mod.config.save_pretrained(str(local_pt_dir))
                torch.save(tmp_mod.state_dict(), str(weights_pt_file))
                del tmp_mod
            except Exception as conv_exc:
                logger.warning("Fast-checkpoint conversion skipped (%s); loading directly.", conv_exc)

        if weights_pt_file.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(local_pt_dir))
            cfg = AutoConfig.from_pretrained(str(local_pt_dir))
            with torch.device("meta"):
                self.model = AutoModelForSequenceClassification.from_config(cfg)
            state_dict = torch.load(
                str(weights_pt_file),
                map_location=self.device,
                weights_only=True,
                mmap=False,
            )
            if target_dtype != torch.bfloat16:
                state_dict = {k: v.to(target_dtype) if v.is_floating_point() else v for k, v in state_dict.items()}
            self.model.load_state_dict(state_dict, assign=True)
            # Materialize any non-persistent meta buffers (e.g. position_ids)
            for mod in self.model.modules():
                for buf_name, buf in list(mod._buffers.items()):
                    if buf is not None and buf.device.type == "meta":
                        if "position_ids" in buf_name:
                            new_buf = torch.arange(buf.shape[-1], device=self.device).expand(buf.shape)
                        else:
                            new_buf = torch.zeros(buf.shape, dtype=buf.dtype, device=self.device)
                        mod.register_buffer(buf_name, new_buf, persistent=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, dtype=target_dtype
            )
            try:
                self.model.to(self.device)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self.device == "cuda":
                    logger.warning("CUDA OOM while loading NLI model; falling back to CPU.")
                    torch.cuda.empty_cache()
                    self.device = "cpu"
                    self.model.to("cpu")
                else:
                    raise

        self.model.eval()
        self._index_to_canonical = self._build_label_mapping()

    def _build_label_mapping(self) -> Dict[int, int]:
        """Map checkpoint-specific output indices to canonical {0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT}."""
        mapping: Dict[int, int] = {}
        id2label = getattr(self.model.config, "id2label", None) or {}
        for idx, raw_label in id2label.items():
            label_lower = str(raw_label).lower()
            if "entail" in label_lower:
                mapping[int(idx)] = ENTAILMENT
            elif "contra" in label_lower:
                mapping[int(idx)] = CONTRADICTION
            elif "neutral" in label_lower:
                mapping[int(idx)] = NEUTRAL

        if len(mapping) != 3:
            # Default DeBERTa-MNLI fallback: 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT
            mapping = {0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT}
        return mapping

    def _format_text(self, answer: str, question: Optional[str]) -> str:
        ans = answer.strip()
        if self.condition_on_question and question:
            q = question.strip()
            return f"{q} {ans}"
        return ans

    @torch.no_grad()
    def predict_batch(
        self, pairs: Sequence[Tuple[str, str]]
    ) -> List[Tuple[int, float]]:
        """Run batched NLI inference on a list of (premise, hypothesis) pairs."""
        results: List[Optional[Tuple[int, float]]] = [None] * len(pairs)
        uncached_indices: List[int] = []
        uncached_pairs: List[Tuple[str, str]] = []

        for idx, pair in enumerate(pairs):
            if pair in self._cache:
                results[idx] = self._cache[pair]
            else:
                uncached_indices.append(idx)
                uncached_pairs.append(pair)

        if uncached_pairs:
            premises = [p[0] for p in uncached_pairs]
            hypotheses = [p[1] for p in uncached_pairs]
            encoded = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            try:
                encoded_dev = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded_dev).logits
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self.device == "cuda":
                    logger.warning("CUDA OOM during NLI forward pass; moving NLI model to CPU.")
                    torch.cuda.empty_cache()
                    self.device = "cpu"
                    self.model.to("cpu")
                    encoded_cpu = {k: v.to("cpu") for k, v in encoded.items()}
                    logits = self.model(**encoded_cpu).logits
                else:
                    raise

            probs = F.softmax(logits, dim=-1)
            confidences, pred_indices = torch.max(probs, dim=-1)

            for batch_pos, orig_idx in enumerate(uncached_indices):
                raw_idx = int(pred_indices[batch_pos].cpu().item())
                conf = float(confidences[batch_pos].cpu().item())
                canonical = self._index_to_canonical.get(raw_idx, NEUTRAL)
                res = (canonical, conf)
                self._cache[uncached_pairs[batch_pos]] = res
                results[orig_idx] = res

        return [r if r is not None else (NEUTRAL, 0.0) for r in results]

    def check_implication(
        self,
        answer1: str,
        answer2: str,
        question: Optional[str] = None,
    ) -> Tuple[int, float]:
        """Check whether `answer1` semantically entails `answer2` (returns canonical label & confidence)."""
        if answer1.strip().lower() == answer2.strip().lower():
            return ENTAILMENT, 1.0
        t1 = self._format_text(answer1, question)
        t2 = self._format_text(answer2, question)
        return self.predict_batch([(t1, t2)])[0]

    def compute_entailment_matrix(
        self,
        unique_responses: Sequence[str],
        question: Optional[str] = None,
    ) -> List[List[int]]:
        """
        Compute the |S_obs| x |S_obs| entailment matrix over unique sampled responses.
        Diagonal and case-insensitive exact matches are set to ENTAILMENT (2); all other
        ordered pairs (i, j) are evaluated in a single batched forward pass.
        """
        n = len(unique_responses)
        matrix = [[NEUTRAL] * n for _ in range(n)]

        pairs_to_eval: List[Tuple[str, str]] = []
        coords: List[Tuple[int, int]] = []

        formatted = [self._format_text(r, question) for r in unique_responses]

        for i in range(n):
            for j in range(n):
                if i == j or unique_responses[i].strip().lower() == unique_responses[j].strip().lower():
                    matrix[i][j] = ENTAILMENT
                else:
                    pairs_to_eval.append((formatted[i], formatted[j]))
                    coords.append((i, j))

        if pairs_to_eval:
            predictions = self.predict_batch(pairs_to_eval)
            for (i, j), (label, _conf) in zip(coords, predictions):
                matrix[i][j] = label

        return matrix
