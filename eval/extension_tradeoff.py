"""
Team Extensions (Scope for 2+ Students — MESIIN594526 Gen AI Final Project).

Implements:
1. Primary Mandatory Extension (2-student scope):
   Accuracy / Cost Trade-Off of Escalation — measures how many API calls are saved (%)
   and how much hybrid accuracy is gained/lost across escalation thresholds τ.
2. Bonus Extension:
   Influence of Sample Size M (e.g. M = 1..5 or M = 3, 5, 10) on EVSE vs. SE AUROC,
   computed directly from cached samples and cached NLI matrices without re-running models!
3. Optional Extension (--with-llm-judge):
   Compares TriviaQA alias string-matching against API LLM-as-a-Judge correctness.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_triviaqa import is_answer_correct_aliases
from src.api_llm import HighLevelAPIClient
from src.config import AppConfig
from src.evse import compute_evse_and_se
from src.local_llm import SampledAnswer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def fetch_or_load_api_answers(
    records: Sequence[Dict[str, object]],
    config: AppConfig,
    call_api: bool,
) -> Dict[str, Dict[str, object]]:
    """
    Load cached high-level API answers for the evaluated TriviaQA subset.
    If `call_api=True`, queries the configured API LLM only for uncached items.
    If `call_api=False` and no API cache exists, uses ground-truth upper-bound oracle
    (clearly labeled) so threshold trade-off curves can also be previewed offline.
    """
    api_cache_path = config.cache_dir / "triviaqa_api_answers.json"
    api_cache: Dict[str, Dict[str, object]] = {}
    if api_cache_path.exists():
        api_cache = json.loads(api_cache_path.read_text(encoding="utf-8"))

    if call_api:
        client = HighLevelAPIClient.from_config(config)
        missing = [r for r in records if str(r["question_id"]) not in api_cache]
        if missing:
            logger.info("Querying API (%s) on %d uncached TriviaQA questions...", client.display_name, len(missing))
            for rec in tqdm(missing, desc="Calling High-Level API"):
                qid = str(rec["question_id"])
                ans = client.answer_question(str(rec["question"]))
                aliases: List[str] = list(rec["aliases"])  # type: ignore[arg-type]
                correct = is_answer_correct_aliases(ans, aliases)
                api_cache[qid] = {
                    "api_model": client.display_name,
                    "api_answer": ans,
                    "api_is_correct": bool(correct),
                    "mode": "real_api",
                }
                api_cache_path.write_text(
                    json.dumps(api_cache, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
    else:
        for rec in records:
            qid = str(rec["question_id"])
            if qid not in api_cache:
                api_cache[qid] = {
                    "api_model": "Oracle Upper-Bound (Offline Preview — run with --call-api for live API)",
                    "api_answer": str(rec["ground_truth"]),
                    "api_is_correct": True,
                    "mode": "oracle_preview",
                }

    return api_cache


def analyze_accuracy_cost_tradeoff(
    records: Sequence[Dict[str, object]],
    api_answers: Dict[str, Dict[str, object]],
    config: AppConfig,
) -> List[Dict[str, float]]:
    """
    Sweep escalation thresholds tau across the observed EVSE distribution and compute:
    - API calls made & API calls saved (%)
    - Hybrid system accuracy (%)
    - Accuracy gain over local-only (%) and accuracy difference vs always-API (%)
    """
    n = len(records)
    evse_vals = np.array([float(r["evse"]) for r in records])
    local_correct = np.array([bool(r["is_correct"]) for r in records])
    api_correct = np.array(
        [bool(api_answers[str(r["question_id"])]["api_is_correct"]) for r in records]
    )

    # Candidate thresholds from always-escalate (-0.01) to never-escalate (max + 0.05)
    grid = np.unique(
        np.concatenate(
            [
                [-0.01],
                np.linspace(float(evse_vals.min()), float(evse_vals.max()), 25),
                [float(evse_vals.max()) + 0.05],
            ]
        )
    )

    local_only_acc = float(np.mean(local_correct))
    api_only_acc = float(np.mean(api_correct))

    rows: List[Dict[str, float]] = []
    for tau in grid:
        escalate_mask = evse_vals > tau
        num_api_calls = int(np.sum(escalate_mask))
        num_saved = n - num_api_calls
        saved_pct = 100.0 * num_saved / n
        escalated_pct = 100.0 * num_api_calls / n

        hybrid_correct = np.where(escalate_mask, api_correct, local_correct)
        hybrid_acc = float(np.mean(hybrid_correct))

        rows.append(
            {
                "threshold_tau": round(float(tau), 4),
                "api_calls": num_api_calls,
                "api_calls_saved": num_saved,
                "api_calls_saved_pct": round(saved_pct, 2),
                "escalation_rate_pct": round(escalated_pct, 2),
                "hybrid_accuracy_pct": round(100.0 * hybrid_acc, 2),
                "gain_vs_local_pct": round(100.0 * (hybrid_acc - local_only_acc), 2),
                "diff_vs_full_api_pct": round(100.0 * (hybrid_acc - api_only_acc), 2),
            }
        )

    csv_path = config.results_dir / "extension_tradeoff_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot 2-panel trade-off visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5), dpi=160)

    taus = [r["threshold_tau"] for r in rows]
    hyb_accs = [r["hybrid_accuracy_pct"] for r in rows]
    saved_pcts = [r["api_calls_saved_pct"] for r in rows]

    ax1.plot(taus, hyb_accs, marker="o", markersize=4, linewidth=2.2, color="#1f77b4", label="Hybrid Accuracy (%)")
    ax1.plot(taus, saved_pcts, marker="s", markersize=4, linewidth=2.0, color="#2ca02c", label="API Calls Saved (%)")
    ax1.axhline(100.0 * local_only_acc, linestyle=":", color="gray", label=f"Local-Only Acc ({100*local_only_acc:.1f}%)")
    ax1.axhline(100.0 * api_only_acc, linestyle="--", color="#d62728", label=f"Always-API Acc ({100*api_only_acc:.1f}%)")
    ax1.set_xlabel("EVSE Escalation Threshold τ (bits)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Accuracy & API Savings vs. EVSE Threshold τ")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Panel 2: Pareto curve (API Calls Saved % vs Hybrid Accuracy %)
    order = np.argsort(saved_pcts)
    ax2.plot(
        np.array(saved_pcts)[order],
        np.array(hyb_accs)[order],
        marker="o",
        linewidth=2.3,
        color="#9467bd",
        label="EVSE Escalation Frontier",
    )
    # Random escalation baseline (linear interpolation between Always-API and Local-Only)
    ax2.plot(
        [0.0, 100.0],
        [100.0 * api_only_acc, 100.0 * local_only_acc],
        linestyle="--",
        color="gray",
        label="Random Escalation Baseline",
    )
    ax2.set_xlabel("API Calls Saved (%)")
    ax2.set_ylabel("Hybrid System Accuracy (%)")
    ax2.set_title("Accuracy / Cost Pareto Frontier")
    ax2.legend(loc="best", fontsize=9)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(config.results_dir / "accuracy_cost_tradeoff.png")
    plt.close(fig)

    logger.info("Saved trade-off CSV and plots to %s", config.results_dir)
    return rows


def analyze_sample_size_influence(
    records: Sequence[Dict[str, object]],
    config: AppConfig,
) -> List[Dict[str, float]]:
    """
    Bonus Extension (Option 3): Study the influence of sample size M (e.g. M = 1..M_max,
    or M = 3, 5, 10) on EVSE vs. SE AUROC by slicing the cached samples & entailment matrices.
    """
    y_wrong = [int(r["is_wrong"]) for r in records]
    if len(set(y_wrong)) < 2:
        logger.warning("Cannot compute AUROC vs M because all items have identical correctness.")
        return []

    max_m = min(len(r["samples"]) for r in records)  # type: ignore[arg-type]
    candidate_ms = [m for m in [2, 3, 4, 5, 7, 10] if m <= max_m]
    if max_m not in candidate_ms:
        candidate_ms.append(max_m)
    candidate_ms = sorted(list(set(candidate_ms)))

    m_results: List[Dict[str, float]] = []
    for m in candidate_ms:
        evse_m: List[float] = []
        se_m: List[float] = []

        for rec in records:
            sub_samples = [SampledAnswer.from_dict(d) for d in rec["samples"][:m]]  # type: ignore[index]
            responses = [s.text for s in sub_samples]
            probs = [s.probability for s in sub_samples]

            full_unique: List[str] = list(rec["unique_responses"])  # type: ignore[arg-type]
            full_matrix: List[List[int]] = list(rec["entailment_matrix_unique"])  # type: ignore[arg-type]

            sub_unique = list(dict.fromkeys(responses))
            idxs = [full_unique.index(u) for u in sub_unique]
            sub_matrix = [[full_matrix[i][j] for j in idxs] for i in idxs]

            res = compute_evse_and_se(responses, probs, sub_matrix)
            evse_m.append(res.evse)
            se_m.append(res.se)

        auroc_e = float(roc_auc_score(y_wrong, evse_m))
        auroc_s = float(roc_auc_score(y_wrong, se_m))
        m_results.append(
            {
                "M": m,
                "auroc_evse": round(auroc_e, 4),
                "auroc_se": round(auroc_s, 4),
            }
        )

    if len(m_results) >= 2:
        fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=160)
        ms = [r["M"] for r in m_results]
        ax.plot(ms, [r["auroc_evse"] for r in m_results], marker="o", linewidth=2.2, label="EVSE")
        ax.plot(ms, [r["auroc_se"] for r in m_results], marker="s", linestyle="--", linewidth=2.0, label="Classical SE")
        ax.set_xticks(ms)
        ax.set_xlabel("Number of Sampled Answers (M)")
        ax.set_ylabel("AUROC (Hallucination Detection)")
        ax.set_title("Influence of Sample Size M on Uncertainty Quantification")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(config.results_dir / "sample_size_influence.png")
        plt.close(fig)

    (config.results_dir / "sample_size_influence.json").write_text(
        json.dumps(m_results, indent=2), encoding="utf-8"
    )
    return m_results


def run_llm_judge_comparison(
    records: Sequence[Dict[str, object]],
    config: AppConfig,
) -> Dict[str, object]:
    """Optional Extension (Option 1): Compare string-matching judgment vs API LLM-as-a-Judge."""
    client = HighLevelAPIClient.from_config(config)
    judge_cache_path = config.cache_dir / "triviaqa_llm_judge.json"
    judge_cache: Dict[str, bool] = (
        json.loads(judge_cache_path.read_text(encoding="utf-8"))
        if judge_cache_path.exists()
        else {}
    )

    for rec in tqdm(records, desc="LLM-as-a-Judge"):
        qid = str(rec["question_id"])
        if qid not in judge_cache:
            verdict = client.judge_correctness(
                question=str(rec["question"]),
                predicted_answer=str(rec["local_answer"]),
                reference_aliases=list(rec["aliases"]),  # type: ignore[arg-type]
            )
            judge_cache[qid] = bool(verdict)
            judge_cache_path.write_text(json.dumps(judge_cache, indent=2), encoding="utf-8")

    str_correct = [bool(r["is_correct"]) for r in records]
    llm_correct = [bool(judge_cache[str(r["question_id"])]) for r in records]
    agreement = float(np.mean([a == b for a, b in zip(str_correct, llm_correct)]))

    evse_scores = [float(r["evse"]) for r in records]
    se_scores = [float(r["se"]) for r in records]
    y_wrong_llm = [int(not c) for c in llm_correct]

    out = {
        "judge_model": client.display_name,
        "string_match_accuracy": round(float(np.mean(str_correct)), 4),
        "llm_judge_accuracy": round(float(np.mean(llm_correct)), 4),
        "judgment_agreement_rate": round(agreement, 4),
        "auroc_evse_llm_judge": round(float(roc_auc_score(y_wrong_llm, evse_scores)), 4)
        if len(set(y_wrong_llm)) == 2
        else None,
        "auroc_se_llm_judge": round(float(roc_auc_score(y_wrong_llm, se_scores)), 4)
        if len(set(y_wrong_llm)) == 2
        else None,
    }
    (config.results_dir / "llm_judge_comparison.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Accuracy/Cost Trade-Off and Sample Size M Extensions.")
    parser.add_argument(
        "--evaluated-file",
        type=str,
        default="",
        help="Path to evaluated TriviaQA JSON (defaults to data/cache/triviaqa_50_m5_evaluated.json).",
    )
    parser.add_argument(
        "--call-api",
        action="store_true",
        help="Query the live High-Level API LLM for escalated answers (requires API_KEY in .env).",
    )
    parser.add_argument(
        "--with-llm-judge",
        action="store_true",
        help="Also run Extension Option 1 (API LLM-as-a-Judge vs string matching).",
    )
    args = parser.parse_args()

    config = AppConfig()
    config.ensure_dirs()

    eval_path = (
        Path(args.evaluated_file)
        if args.evaluated_file
        else config.cache_dir / "triviaqa_50_m5_evaluated.json"
    )
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Evaluated TriviaQA cache not found at {eval_path}. Run `python eval/run_triviaqa.py` first."
        )

    records = json.loads(eval_path.read_text(encoding="utf-8"))
    api_answers = fetch_or_load_api_answers(records, config, call_api=args.call_api)
    tradeoff_rows = analyze_accuracy_cost_tradeoff(records, api_answers, config)
    m_rows = analyze_sample_size_influence(records, config)

    print("\n" + "=" * 72)
    print("EXTENSION 1: ACCURACY / COST TRADE-OFF ACROSS ESCALATION THRESHOLDS")
    print("=" * 72)
    print(f"{'Threshold τ':>12} | {'API Saved %':>12} | {'Hybrid Acc %':>13} | {'Gain vs Local':>14}")
    print("-" * 72)
    for row in tradeoff_rows[:: max(1, len(tradeoff_rows) // 8)]:
        print(
            f"{row['threshold_tau']:12.3f} | "
            f"{row['api_calls_saved_pct']:11.1f}% | "
            f"{row['hybrid_accuracy_pct']:12.1f}% | "
            f"{row['gain_vs_local_pct']:+13.1f}%"
        )

    if m_rows:
        print("\nEXTENSION 2 (BONUS): INFLUENCE OF SAMPLE SIZE M")
        for r in m_rows:
            print(f"  M = {r['M']:2d} -> AUROC(EVSE) = {r['auroc_evse']:.4f} | AUROC(SE) = {r['auroc_se']:.4f}")

    if args.with_llm_judge:
        judge_summary = run_llm_judge_comparison(records, config)
        print("\nEXTENSION 3 (BONUS): LLM-AS-A-JUDGE COMPARISON")
        print(json.dumps(judge_summary, indent=2))

    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
