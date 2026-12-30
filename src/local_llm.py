"""
Local Lite LLM backends (Ollama & Hugging Face Transformers) with token log-probability extraction.

Implements Step 1 of EVSE (Kunitomo-Jacquin et al., EACL 2026):
- Prompt: "Answer the following question as briefly as possible.\n{question}"
- Sampling hyperparameters from Section 4.1 of the paper: M = 5, T = 1.0, top_k = 50, top_p = 0.9
- Sequence probability: p(s | x) = prod_t p(t | t_<t, x) = exp(sum_t log p(t | t_<t, x))
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Protocol

import requests

from src.config import AppConfig, SAMPLING_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


@dataclass
class SampledAnswer:
    """Single sampled short answer with token-level log-probabilities."""

    text: str
    tokens: List[str]
    token_logprobs: List[float]
    sequence_logprob: float
    probability: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "SampledAnswer":
        return cls(
            text=str(data["text"]),
            tokens=[str(t) for t in data.get("tokens", [])],  # type: ignore[attr-defined]
            token_logprobs=[float(lp) for lp in data["token_logprobs"]],  # type: ignore[attr-defined]
            sequence_logprob=float(data["sequence_logprob"]),  # type: ignore[arg-type]
            probability=float(data["probability"]),  # type: ignore[arg-type]
        )


def _clean_short_answer(raw: str) -> str:
    """Normalize whitespace and keep the concise first-line answer."""
    cleaned = raw.strip()
    if "\n" in cleaned:
        first_non_empty = next((line.strip() for line in cleaned.splitlines() if line.strip()), "")
        cleaned = first_non_empty
    return cleaned.strip(" \"'") or raw.strip() or "(empty)"


class LocalLLMBackend(Protocol):
    """Protocol implemented by both Ollama and Hugging Face local lite LLM wrappers."""

    @property
    def display_name(self) -> str: ...

    def sample_answers(
        self,
        question: str,
        num_samples: int = 5,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        max_new_tokens: int = 24,
    ) -> List[SampledAnswer]: ...


class OllamaLocalLLM:
    """
    Local Lite LLM running through Ollama's `/api/generate` endpoint with `logprobs: true`.
    Automatically starts `ollama serve` if not running and gracefully falls back to CPU
    (`num_gpu=0`) if the host GPU driver reports a CUDA kernel/VRAM error.
    """

    def __init__(
        self,
        model_name: str = "llama3.1:latest",
        base_url: str = "http://127.0.0.1:11434",
        timeout: int = 120,
        force_cpu: Optional[bool] = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._force_cpu = force_cpu
        self._model_size_label: Optional[str] = None

    @property
    def display_name(self) -> str:
        size_str = f", {self._model_size_label}" if self._model_size_label else ""
        mode = "CPU" if self._force_cpu else "Local"
        return f"Ollama / {self.model_name} ({mode}{size_str})"

    def ensure_server_running(self) -> None:
        """Verify Ollama server reachability; auto-launch `ollama serve` in background if installed."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            if resp.status_code == 200:
                self._extract_model_metadata(resp.json())
                return
        except requests.RequestException:
            pass

        if shutil.which("ollama"):
            logger.info("Ollama server not reachable; starting `ollama serve` in background...")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            ollama_env = dict(**__import__("os").environ)
            if self._force_cpu:
                ollama_env["CUDA_VISIBLE_DEVICES"] = "-1"
                ollama_env["OLLAMA_LLM_LIBRARY"] = "cpu"
                ollama_env["OLLAMA_MAX_LOADED_MODELS"] = "1"
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=ollama_env,
                creationflags=creationflags,
            )
            for _ in range(10):
                time.sleep(1.0)
                try:
                    resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
                    if resp.status_code == 200:
                        self._extract_model_metadata(resp.json())
                        return
                except requests.RequestException:
                    continue

        raise RuntimeError(
            f"Could not connect to Ollama at {self.base_url}. "
            "Make sure Ollama is installed and running (`ollama serve`)."
        )

    def _extract_model_metadata(self, tags_payload: dict) -> None:
        for item in tags_payload.get("models", []):
            if item.get("name") == self.model_name:
                details = item.get("details", {})
                param_size = details.get("parameter_size")
                quant = details.get("quantization_level")
                if param_size and quant:
                    self._model_size_label = f"{param_size} {quant}"
                elif param_size:
                    self._model_size_label = str(param_size)
                break

    def _generate_once(
        self,
        prompt: str,
        temperature: float,
        top_k: int,
        top_p: float,
        max_new_tokens: int,
        seed: Optional[int] = None,
        keep_alive: object = "30s",
    ) -> SampledAnswer:
        options: Dict[str, object] = {
            "num_ctx": 256,
            "num_predict": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "stop": ["\n\n", "Question:"],
        }
        if seed is not None:
            options["seed"] = seed
        if self._force_cpu:
            options["num_gpu"] = 0

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "logprobs": True,
            "keep_alive": keep_alive,
            "options": options,
        }

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )

        # Auto-fallback to CPU if local CUDA runtime / VRAM fails on GPU load
        if resp.status_code != 200 and not self._force_cpu:
            err_lower = resp.text.lower()
            if "cuda" in err_lower or "out-of-memory" in err_lower or "out of memory" in err_lower:
                logger.warning(
                    "Ollama GPU load failed (%s); automatically retrying on CPU (num_gpu=0).",
                    resp.text[:160],
                )
                self._force_cpu = True
                options["num_gpu"] = 0
                resp = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=self.timeout,
                )

        if resp.status_code != 200:
            raise RuntimeError(f"Ollama generation failed ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        if "logprobs" not in data or data["logprobs"] is None:
            raise RuntimeError(
                "Ollama response did not include `logprobs`. "
                "Please ensure Ollama >= 0.12 is installed."
            )

        raw_text = str(data.get("response", ""))
        logprobs_entries = data.get("logprobs", [])

        tokens: List[str] = []
        token_logprobs: List[float] = []
        acc_text = ""

        for entry in logprobs_entries:
            tok = str(entry.get("token", ""))
            lp = float(entry.get("logprob", 0.0))
            tokens.append(tok)
            token_logprobs.append(lp)
            acc_text += tok
            # Stop accumulating tokens past a newline if the model tried to continue chatting
            if "\n" in acc_text.lstrip():
                break

        seq_logprob = float(sum(token_logprobs)) if token_logprobs else -20.0
        prob = float(math.exp(max(seq_logprob, -100.0)))
        cleaned = _clean_short_answer(raw_text)

        return SampledAnswer(
            text=cleaned,
            tokens=tokens,
            token_logprobs=token_logprobs,
            sequence_logprob=seq_logprob,
            probability=prob,
        )

    def sample_answers(
        self,
        question: str,
        num_samples: int = 5,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        max_new_tokens: int = 24,
    ) -> List[SampledAnswer]:
        self.ensure_server_running()
        prompt = SAMPLING_PROMPT_TEMPLATE.format(question=question.strip())
        samples: List[SampledAnswer] = []
        base_seed = int(time.time() * 1000) % 1_000_000
        for idx in range(num_samples):
            # Unload llama-server immediately after the final sample to free ~350 MB RAM
            ka: object = 0 if (idx == num_samples - 1) else "30s"
            sample = self._generate_once(
                prompt=prompt,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                seed=base_seed + idx * 997,
                keep_alive=ka,
            )
            samples.append(sample)
        return samples


class HuggingFaceLocalLLM:
    """
    Local Lite LLM running through Hugging Face `transformers` (`AutoModelForCausalLM`).
    Always exposes exact token log-probabilities including the end-of-sequence (EOS) token
    via `compute_transition_scores(..., normalize_logits=True)`.
    """

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
        device: Optional[str] = None,
    ) -> None:
        import gc
        from pathlib import Path
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        target_dtype = torch.float16 if self.device == "cuda" else torch.bfloat16

        logger.info("Loading Hugging Face CausalLM '%s' on %s...", model_name, self.device)
        cache_slug = model_name.replace("/", "__").replace(":", "_")
        local_pt_dir = (
            Path(__file__).resolve().parent.parent / ".hf_cache" / f"{cache_slug}_bf16_pt"
        )
        weights_pt_file = local_pt_dir / "weights_bf16.pt"

        if not weights_pt_file.exists():
            try:
                local_pt_dir.mkdir(parents=True, exist_ok=True)
                tmp_tok = AutoTokenizer.from_pretrained(model_name)
                tmp_mod = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
                tmp_tok.save_pretrained(str(local_pt_dir))
                tmp_mod.config.save_pretrained(str(local_pt_dir))
                torch.save(tmp_mod.state_dict(), str(weights_pt_file))
                del tmp_mod
                gc.collect()
            except Exception as conv_exc:
                logger.warning("Fast CausalLM checkpoint conversion skipped (%s).", conv_exc)

        if weights_pt_file.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(local_pt_dir))
            cfg = AutoConfig.from_pretrained(str(local_pt_dir))
            with torch.device("meta"):
                self.model = AutoModelForCausalLM.from_config(cfg)
            state_dict = torch.load(
                str(weights_pt_file),
                map_location=self.device,
                weights_only=True,
                mmap=False,
            )
            if target_dtype != torch.bfloat16:
                state_dict = {
                    k: v.to(target_dtype) if v.is_floating_point() else v
                    for k, v in state_dict.items()
                }
            self.model.load_state_dict(state_dict, strict=False, assign=True)
            if hasattr(self.model, "tie_weights"):
                self.model.tie_weights()
            # Materialize any non-persistent meta buffers (e.g. rotary embedding inv_freq)
            head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
            rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
            for mod in self.model.modules():
                for buf_name, buf in list(mod._buffers.items()):
                    if buf is not None and buf.device.type == "meta":
                        if "inv_freq" in buf_name:
                            dim = buf.shape[-1] * 2
                            inv_freq = 1.0 / (
                                rope_theta
                                ** (torch.arange(0, dim, 2, dtype=torch.float32, device=self.device) / dim)
                            )
                            mod.register_buffer(buf_name, inv_freq, persistent=False)
                        else:
                            mod.register_buffer(
                                buf_name,
                                torch.zeros(buf.shape, dtype=buf.dtype, device=self.device),
                                persistent=False,
                            )
            del state_dict
            gc.collect()
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=target_dtype)
            self.model.to(self.device)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model.eval()

        num_params = sum(p.numel() for p in self.model.parameters()) / 1e6
        self._param_str = (
            f"{num_params / 1000:.2f}B params" if num_params >= 950 else f"{num_params:.0f}M params"
        )

    @property
    def display_name(self) -> str:
        return f"HuggingFace / {self.model_name} ({self._param_str}, {self.device.upper()})"

    def sample_answers(
        self,
        question: str,
        num_samples: int = 5,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        max_new_tokens: int = 24,
    ) -> List[SampledAnswer]:
        import torch

        user_msg = SAMPLING_PROMPT_TEMPLATE.format(question=question.strip())
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            prompt_text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = f"{user_msg}\nAnswer:"

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                do_sample=True,
                num_return_sequences=num_samples,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )

        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )

        gen_tokens_batch = outputs.sequences[:, input_len:]
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        results: List[SampledAnswer] = []
        for row_idx in range(num_samples):
            tok_ids = gen_tokens_batch[row_idx].tolist()
            scores = transition_scores[row_idx].tolist()

            valid_toks: List[str] = []
            valid_lps: List[float] = []
            active_ids: List[int] = []

            for tid, lp in zip(tok_ids, scores):
                if math.isinf(lp) or math.isnan(lp):
                    break
                tok_str = self.tokenizer.decode([tid])
                valid_toks.append(tok_str)
                valid_lps.append(float(lp))
                if tid != eos_id and tid != pad_id:
                    active_ids.append(tid)
                # Include the EOS token probability once, then stop before padding
                if tid == eos_id:
                    break

            decoded = self.tokenizer.decode(active_ids, skip_special_tokens=True)
            cleaned = _clean_short_answer(decoded)
            seq_lp = float(sum(valid_lps)) if valid_lps else -20.0
            prob = float(math.exp(max(seq_lp, -100.0)))

            results.append(
                SampledAnswer(
                    text=cleaned,
                    tokens=valid_toks,
                    token_logprobs=valid_lps,
                    sequence_logprob=seq_lp,
                    probability=prob,
                )
            )

        import gc

        del outputs, transition_scores, gen_tokens_batch, inputs
        gc.collect()
        return results


def build_local_llm(config: AppConfig) -> LocalLLMBackend:
    """Factory instantiating either OllamaLocalLLM or HuggingFaceLocalLLM from config."""
    if config.local_backend == "huggingface":
        return HuggingFaceLocalLLM(model_name=config.local_model_name)
    return OllamaLocalLLM(
        model_name=config.local_model_name,
        base_url=config.ollama_base_url,
        force_cpu=config.ollama_force_cpu,
    )
