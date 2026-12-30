"""
Requirement 5 — Mini-Evaluation on 50 Questions from TriviaQA (Hugging Face).

Features:
1. Loads 50 reproducible questions from `mandarjoshi/trivia_qa` (`rc.nocontext`, validation).
2. Incremental disk caching (`data/cache/triviaqa_samples.json`) so sampled answers and
   token log-probabilities are never lost or unnecessarily recomputed.
3. Judges correctness via normalized TriviaQA reference alias matching.
4. Computes AUROC of EVSE and SE for hallucination detection (high score -> wrong answer).
5. Selects the optimal escalation threshold via Youden's J statistic on the ROC curve
   and saves `data/results/roc_evse_vs_se.png` + `data/results/mini_eval_summary.json`.
"""

from __future__ import annotations

import os

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HF_DIR = os.path.join(_PROJECT_DIR, ".hf_cache")
os.makedirs(os.path.join(_HF_DIR, "tmp"), exist_ok=True)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", _HF_DIR)
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_HF_DIR, "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(_HF_DIR, "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import gc
import json
import logging
import re
import string
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import select_best_local_answer
from src.config import AppConfig
from src.evse import compute_evse_and_se
from src.local_llm import SampledAnswer, build_local_llm
from src.nli_clustering import DebertaNLIModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def normalize_answer_text(text: str) -> str:
    """Lowercase, remove punctuation/articles, and collapse whitespace for alias matching."""
    text = text.lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_answer_correct_aliases(predicted: str, aliases: Sequence[str]) -> bool:
    """
    Requirement 5 correctness criterion:
    Check whether at least one TriviaQA reference answer (alias) appears in the model's answer.
    """
    norm_pred = normalize_answer_text(predicted)
    if not norm_pred:
        return False

    for alias in aliases:
        norm_alias = normalize_answer_text(alias)
        if not norm_alias:
            continue
        # Match whole-word alias inside normalized prediction (or exact equality)
        pattern = rf"(?:^|\s){re.escape(norm_alias)}(?:$|\s)"
        if re.search(pattern, norm_pred) or (len(norm_alias) >= 4 and norm_alias in norm_pred):
            return True
    return False


def load_triviaqa_subset(num_questions: int = 50, seed: int = 42) -> List[Dict[str, object]]:
    """Load `num_questions` shuffled questions from TriviaQA validation split."""
    from datasets import load_dataset

    logger.info("Loading TriviaQA (`mandarjoshi/trivia_qa`, rc.nocontext, validation)...")
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    shuffled = ds.shuffle(seed=seed)
    subset = shuffled.select(range(min(num_questions, len(shuffled))))

    items: List[Dict[str, object]] = []
    for row in subset:
        ans_obj = row["answer"]
        aliases = list(dict.fromkeys([ans_obj["value"]] + list(ans_obj.get("aliases", []))))
        items.append(
            {
                "question_id": str(row["question_id"]),
                "question": str(row["question"]).strip(),
                "ground_truth": str(ans_obj["value"]),
                "aliases": aliases,
            }
        )
    del subset, shuffled, ds
    gc.collect()
    return items


def choose_optimal_threshold(y_wrong: Sequence[int], scores: Sequence[float]) -> Dict[str, float]:
    """
    Choose escalation threshold maximizing Youden's J = TPR - FPR on the ROC curve,
    balancing hallucination detection rate against unnecessary API escalations.
    """
    fpr, tpr, thresholds = roc_curve(y_wrong, scores)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    chosen = float(thresholds[best_idx])
    if np.isinf(chosen):
        chosen = float(np.median(scores))
    return {
        "threshold": round(chosen, 4),
        "tpr_hallucination_recall": round(float(tpr[best_idx]), 4),
        "fpr_false_escalation_rate": round(float(fpr[best_idx]), 4),
        "youden_j": round(float(j_scores[best_idx]), 4),
    }


def plot_roc_curves(
    y_wrong: Sequence[int],
    evse_scores: Sequence[float],
    se_scores: Sequence[float],
    auroc_evse: float,
    auroc_se: float,
    threshold_info: Dict[str, float],
    output_path: Path,
) -> None:
    """Plot and save ROC comparison curve between EVSE and classical SE."""
    fpr_evse, tpr_evse, _ = roc_curve(y_wrong, evse_scores)
    fpr_se, tpr_se, _ = roc_curve(y_wrong, se_scores)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=160)
    ax.plot(
        fpr_evse,
        tpr_evse,
        label=f"EVSE (AUROC = {auroc_evse:.3f})",
        linewidth=2.4,
        color="#1f77b4",
    )
    ax.plot(
        fpr_se,
        tpr_se,
        label=f"Classical SE (AUROC = {auroc_se:.3f})",
        linewidth=2.0,
        linestyle="--",
        color="#ff7f0e",
    )
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Random baseline (0.500)")

    ax.scatter(
        [threshold_info["fpr_false_escalation_rate"]],
        [threshold_info["tpr_hallucination_recall"]],
        color="#d62728",
        s=75,
        zorder=5,
        label=f"Chosen Threshold τ = {threshold_info['threshold']:.2f} bits",
    )

    ax.set_title("Hallucination Detection on TriviaQA (50 Questions): EVSE vs. SE", fontsize=12)
    ax.set_xlabel("False Escalation Rate (FPR on Correct Answers)", fontsize=10.5)
    ax.set_ylabel("Hallucination Detection Rate (TPR on Wrong Answers)", fontsize=10.5)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_evaluation(
    num_questions: int = 50,
    num_samples: int = 5,
    seed: int = 42,
    recompute_scores_only: bool = False,
) -> Dict[str, object]:
    config = AppConfig()
    config.ensure_dirs()

    samples_cache_path = config.cache_dir / f"triviaqa_{num_questions}_m{num_samples}_samples.json"
    eval_output_path = config.cache_dir / f"triviaqa_{num_questions}_m{num_samples}_evaluated.json"

    cached_samples: Dict[str, Dict[str, object]] = {}
    if samples_cache_path.exists():
        cached_samples = json.loads(samples_cache_path.read_text(encoding="utf-8"))
        logger.info("Loaded %d cached TriviaQA items from %s", len(cached_samples), samples_cache_path)

    if recompute_scores_only and not cached_samples:
        raise FileNotFoundError(
            f"No cached samples found at {samples_cache_path}. Run without --recompute-only first."
        )

    questions = (
        list(cached_samples.values())
        if (recompute_scores_only and len(cached_samples) >= num_questions)
        else load_triviaqa_subset(num_questions=num_questions, seed=seed)
    )

    # Step 1: Sample from Local Lite LLM for any question not yet in cache
    missing = [q for q in questions if str(q["question_id"]) not in cached_samples]
    local_model_label = config.local_model_name
    if missing and not recompute_scores_only:
        local_llm = build_local_llm(config)
        local_model_label = local_llm.display_name
        logger.info("Sampling M=%d answers on %d uncached TriviaQA questions...", num_samples, len(missing))
        for item in tqdm(missing, desc="Sampling Local LLM"):
            qid = str(item["question_id"])
            samples = local_llm.sample_answers(
                question=str(item["question"]),
                num_samples=num_samples,
            )
            record = {
                **item,
                "local_model": local_model_label,
                "samples": [s.to_dict() for s in samples],
            }
            cached_samples[qid] = record
            # Incremental save after every question
            samples_cache_path.write_text(
                json.dumps(cached_samples, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    # Step 2: Run NLI + EVSE/SE and evaluate correctness
    nli_model = DebertaNLIModel(model_name=config.nli_model_name)
    evaluated_records: List[Dict[str, object]] = []

    ordered_qids = [str(q["question_id"]) for q in questions][:num_questions]
    logger.info("Computing NLI clustering, EVSE, SE, and alias correctness on %d items...", len(ordered_qids))

    for qid in tqdm(ordered_qids, desc="Computing EVSE & SE"):
        rec = cached_samples[qid]
        q_text = str(rec["question"])
        aliases: List[str] = list(rec["aliases"])  # type: ignore[arg-type]
        samples_objs = [SampledAnswer.from_dict(d) for d in rec["samples"]]  # type: ignore[union-attr]

        responses = [s.text for s in samples_objs]
        probs = [s.probability for s in samples_objs]
        unique_resps = list(dict.fromkeys(responses))

        ent_matrix = nli_model.compute_entailment_matrix(unique_resps, question=q_text)
        evse_res = compute_evse_and_se(responses, probs, ent_matrix)
        best_local = select_best_local_answer(samples_objs, evse_res)
        correct = is_answer_correct_aliases(best_local, aliases)

        evaluated_records.append(
            {
                "question_id": qid,
                "question": q_text,
                "ground_truth": rec["ground_truth"],
                "aliases": aliases,
                "local_model": rec.get("local_model", local_model_label),
                "local_answer": best_local,
                "is_correct": bool(correct),
                "is_wrong": int(not correct),
                "evse": round(evse_res.evse, 5),
                "se": round(evse_res.se, 5),
                "unobserved_mass": round(evse_res.unobserved_mass, 5),
                "entailment_matrix_unique": ent_matrix,
                "unique_responses": unique_resps,
                "samples": rec["samples"],
            }
        )

    eval_output_path.write_text(
        json.dumps(evaluated_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Step 3: Compute AUROC & optimal threshold
    y_wrong = [int(r["is_wrong"]) for r in evaluated_records]
    evse_scores = [float(r["evse"]) for r in evaluated_records]
    se_scores = [float(r["se"]) for r in evaluated_records]
    local_accuracy = 1.0 - float(np.mean(y_wrong))

    if len(set(y_wrong)) < 2:
        logger.warning("All answers had identical correctness; AUROC is undefined (defaulting to 0.5).")
        auroc_evse = 0.5
        auroc_se = 0.5
        threshold_info = {
            "threshold": float(np.median(evse_scores)),
            "tpr_hallucination_recall": 0.0,
            "fpr_false_escalation_rate": 0.0,
            "youden_j": 0.0,
        }
    else:
        auroc_evse = float(roc_auc_score(y_wrong, evse_scores))
        auroc_se = float(roc_auc_score(y_wrong, se_scores))
        threshold_info = choose_optimal_threshold(y_wrong, evse_scores)
        roc_plot_path = config.results_dir / "roc_evse_vs_se.png"
        plot_roc_curves(
            y_wrong,
            evse_scores,
            se_scores,
            auroc_evse,
            auroc_se,
            threshold_info,
            roc_plot_path,
        )

    # Find an illustrative example where local model was wrong and EVSE > threshold triggered escalation
    tau = threshold_info["threshold"]
    escalation_examples = [
        r for r in evaluated_records if (not r["is_correct"]) and float(r["evse"]) > tau
    ]

    summary = {
        "num_questions": len(evaluated_records),
        "num_samples_M": num_samples,
        "local_model": evaluated_records[0]["local_model"] if evaluated_records else local_model_label,
        "nli_model": config.nli_model_name,
        "local_accuracy": round(local_accuracy, 4),
        "num_correct": int(sum(1 for r in evaluated_records if r["is_correct"])),
        "num_wrong": int(sum(y_wrong)),
        "auroc_evse": round(auroc_evse, 4),
        "auroc_se": round(auroc_se, 4),
        "recommended_threshold": threshold_info,
        "example_escalated_hallucination": escalation_examples[0] if escalation_examples else None,
    }

    summary_path = config.results_dir / "mini_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 68)
    print(f"TRIVIAQA MINI-EVALUATION SUMMARY ({len(evaluated_records)} Questions, M={num_samples})")
    print("=" * 68)
    print(f"Local Model          : {summary['local_model']}")
    print(f"Local Base Accuracy  : {local_accuracy * 100:.1f}% ({summary['num_correct']}/{len(evaluated_records)})")
    print(f"AUROC (EVSE)         : {auroc_evse:.4f}")
    print(f"AUROC (Classical SE) : {auroc_se:.4f}")
    print(f"Recommended Threshold: τ = {tau:.4f} bits (Youden's J = {threshold_info['youden_j']:.3f})")
    print(f"  -> Hallucinations caught (TPR): {threshold_info['tpr_hallucination_recall'] * 100:.1f}%")
    print(f"  -> False escalations     (FPR): {threshold_info['fpr_false_escalation_rate'] * 100:.1f}%")
    print(f"Saved ROC curve & JSON to: {config.results_dir}")
    print("=" * 68 + "\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TriviaQA 50-question EVSE Mini-Evaluation.")
    parser.add_argument("--num-questions", type=int, default=50, help="Number of TriviaQA questions.")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of samples M per question.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for TriviaQA subset.")
    parser.add_argument(
        "--recompute-only",
        action="store_true",
        help="Recompute NLI/EVSE/AUROC from cached samples without calling the local LLM.",
    )
    args = parser.parse_args()
    run_evaluation(
        num_questions=args.num_questions,
        num_samples=args.num_samples,
        seed=args.seed,
        recompute_scores_only=args.recompute_only,
    )


if __name__ == "__main__":
    main()
