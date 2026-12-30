"""Command-Line Interface (CLI) alternative to test the Hybrid EVSE Assistant in terminal."""

from __future__ import annotations

import os

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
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

from src.assistant import HybridEVSEAssistant
from src.config import AppConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI for the Hybrid Local / API EVSE Assistant.")
    parser.add_argument("question", nargs="?", default="", help="Question to ask (interactive loop if omitted).")
    parser.add_argument("--threshold", type=float, default=None, help="Override EVSE escalation threshold τ.")
    parser.add_argument("--samples", type=int, default=None, help="Override number of local samples M.")
    args = parser.parse_args()

    cfg = AppConfig()
    assistant = HybridEVSEAssistant(config=cfg)

    def ask_once(q: str) -> None:
        res = assistant.answer(q, threshold=args.threshold, num_samples=args.samples)
        print("\n" + "=" * 72)
        print(f"Question         : {res.question}")
        print(f"Sampled Answers  :")
        for idx, s in enumerate(res.sampled_answers, start=1):
            print(f"  [{idx}] {s.text!r:35s} | p(s|x) = {s.probability:.4f} (logp = {s.sequence_logprob:.3f})")
        print("-" * 72)
        print(f"EVSE Score       : {res.evse_result.evse:.3f} bits  (Threshold τ = {res.threshold:.2f} bits)")
        print(f"Classical SE     : {res.evse_result.se:.3f} bits")
        print(f"Unobserved Mass  : m(Θ|x) = {res.evse_result.unobserved_mass:.3f}")
        print(f"Decision         : {'ESCALATED TO API' if res.escalated else 'ANSWERED LOCALLY'}")
        print(f"Model Used       : {res.model_used}")
        print(f"Final Answer     : {res.final_answer}")
        if res.api_error:
            print(f"API Warning      : {res.api_error}")
        print("=" * 72 + "\n")

    if args.question.strip():
        ask_once(args.question.strip())
    else:
        print("Hybrid EVSE Assistant CLI (type 'exit' or 'quit' to leave)")
        while True:
            try:
                q = input("\nQuestion > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            ask_once(q)


if __name__ == "__main__":
    main()
