"""
Hybrid Local / API Assistant orchestrated by Evidential Semantic Entropy (EVSE).

Workflow:
1. Sample M = 5 short answers and token log-probabilities from the Local Lite LLM.
2. Compute pairwise NLI entailments (`microsoft/deberta-large-mnli`) over unique answers.
3. Compute EVSE and SE (in bits) and select the dominant local answer.
4. If EVSE <= threshold -> return the Local Lite LLM answer (confident, 0 API cost).
   If EVSE >  threshold -> escalate to the High-Level API LLM and return its answer.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

from src.api_llm import HighLevelAPIClient
from src.config import AppConfig
from src.evse import EVSEResult, compute_evse_and_se
from src.local_llm import LocalLLMBackend, SampledAnswer, build_local_llm
from src.nli_clustering import DebertaNLIModel

logger = logging.getLogger(__name__)


@dataclass
class AssistantResponse:
    """Full result of answering a question with the hybrid EVSE assistant."""

    question: str
    final_answer: str
    local_answer: str
    api_answer: Optional[str]
    escalated: bool
    answered_by: str  # "Local" or "API"
    model_used: str
    threshold: float
    evse_result: EVSEResult
    sampled_answers: List[SampledAnswer]
    local_latency_s: float
    nli_evse_latency_s: float
    api_latency_s: float
    total_latency_s: float
    api_error: Optional[str] = None


def select_best_local_answer(
    sampled_answers: Sequence[SampledAnswer],
    evse_result: EVSEResult,
) -> str:
    """
    Select the local model's primary answer as the highest-probability answer
    belonging to the semantic cluster with maximum evidential mass m(c | x).
    """
    if not evse_result.clusters_summary:
        return sampled_answers[0].text if sampled_answers else ""

    best_cluster = max(
        evse_result.clusters_summary,
        key=lambda c: float(c["raw_mass"]),  # type: ignore[arg-type]
    )
    cluster_members = set(best_cluster["members"])  # type: ignore[arg-type]
    candidates = [s for s in sampled_answers if s.text in cluster_members]
    if not candidates:
        return str(best_cluster["members"][0])  # type: ignore[index]
    best_sample = max(candidates, key=lambda s: s.probability)
    return best_sample.text


class HybridEVSEAssistant:
    """End-to-end hybrid assistant combining a local lite LLM, DeBERTa NLI, EVSE, and API escalation."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        local_llm: Optional[LocalLLMBackend] = None,
        nli_model: Optional[DebertaNLIModel] = None,
        api_client: Optional[HighLevelAPIClient] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.config.ensure_dirs()
        self.local_llm = local_llm or build_local_llm(self.config)
        self.nli_model = nli_model or DebertaNLIModel(model_name=self.config.nli_model_name)
        self.api_client = api_client or HighLevelAPIClient.from_config(self.config)

    def quantify_from_samples(
        self,
        question: str,
        sampled_answers: Sequence[SampledAnswer],
    ) -> EVSEResult:
        """Compute NLI entailments, EVSE, and SE from an already-sampled list of M answers."""
        responses = [s.text for s in sampled_answers]
        probs = [s.probability for s in sampled_answers]
        unique_responses = list(dict.fromkeys(responses))
        ent_matrix = self.nli_model.compute_entailment_matrix(unique_responses, question=question)
        return compute_evse_and_se(responses, probs, ent_matrix)

    def answer(
        self,
        question: str,
        threshold: Optional[float] = None,
        num_samples: Optional[int] = None,
    ) -> AssistantResponse:
        """Run the hybrid assistant on `question`, escalating to the API only if EVSE > threshold."""
        t_start = time.perf_counter()
        active_threshold = self.config.evse_threshold if threshold is None else float(threshold)
        m_samples = self.config.num_samples if num_samples is None else int(num_samples)

        # 1. Local sampling + log-probabilities
        t0 = time.perf_counter()
        samples = self.local_llm.sample_answers(question=question, num_samples=m_samples)
        local_latency = time.perf_counter() - t0

        # 2. NLI clustering + EVSE & SE computation
        t1 = time.perf_counter()
        evse_res = self.quantify_from_samples(question=question, sampled_answers=samples)
        nli_latency = time.perf_counter() - t1

        local_best = select_best_local_answer(samples, evse_res)

        # 3. Escalation decision
        escalated = evse_res.evse > active_threshold
        api_answer: Optional[str] = None
        api_error: Optional[str] = None
        api_latency = 0.0

        if escalated:
            t2 = time.perf_counter()
            try:
                api_answer = self.api_client.answer_question(question)
                final_answer = api_answer
                answered_by = "API"
                model_used = self.api_client.display_name
            except Exception as exc:  # noqa: BLE001
                logger.error("API escalation failed: %s", exc)
                api_error = str(exc)
                final_answer = local_best
                answered_by = "Local (API Fallback)"
                model_used = self.local_llm.display_name
            api_latency = time.perf_counter() - t2
        else:
            final_answer = local_best
            answered_by = "Local"
            model_used = self.local_llm.display_name

        total_latency = time.perf_counter() - t_start

        return AssistantResponse(
            question=question,
            final_answer=final_answer,
            local_answer=local_best,
            api_answer=api_answer,
            escalated=escalated,
            answered_by=answered_by,
            model_used=model_used,
            threshold=active_threshold,
            evse_result=evse_res,
            sampled_answers=list(samples),
            local_latency_s=local_latency,
            nli_evse_latency_s=nli_latency,
            api_latency_s=api_latency,
            total_latency_s=total_latency,
            api_error=api_error,
        )
