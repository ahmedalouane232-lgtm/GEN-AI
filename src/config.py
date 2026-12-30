"""Central configuration loaded from environment variables / .env file."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Store Hugging Face models/datasets & temp downloads on the project drive (B:)
_LOCAL_HF_CACHE = PROJECT_ROOT / ".hf_cache"
_LOCAL_TMP_DIR = _LOCAL_HF_CACHE / "tmp"
_LOCAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_LOCAL_HF_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(_LOCAL_HF_CACHE / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(_LOCAL_HF_CACHE / "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

load_dotenv(PROJECT_ROOT / ".env", override=True)

SAMPLING_PROMPT_TEMPLATE = (
    "Answer the following question as briefly as possible.\n{question}"
)

JUDGE_PROMPT_TEMPLATE = (
    "We are assessing the quality of answers to the following question: {question}\n"
    "The following are expected answers to this question: {correct_answers}.\n"
    "The proposed answer is: {predicted_answer}\n"
    "Within the context of the question, does the proposed answer mean the same "
    "as any of the expected answers?\n"
    "Respond only with yes or no.\n"
    "Response:"
)


@dataclass
class AppConfig:
    """Runtime settings for the hybrid EVSE assistant."""

    def __init__(self) -> None:
        load_dotenv(PROJECT_ROOT / ".env", override=True)
        self.local_backend = os.getenv("LOCAL_BACKEND", "huggingface").strip().lower()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.local_model_name = os.getenv("LOCAL_MODEL_NAME", "HuggingFaceTB/SmolLM2-135M-Instruct").strip()
        self.ollama_force_cpu = os.getenv("OLLAMA_FORCE_CPU", "true").strip().lower() in {"1", "true", "yes"}
        self.nli_model_name = os.getenv("NLI_MODEL_NAME", "cross-encoder/nli-deberta-v3-xsmall").strip()
        self.num_samples = int(os.getenv("NUM_SAMPLES", "5"))
        self.evse_threshold = float(os.getenv("EVSE_THRESHOLD", "1.25"))
        self.api_provider = os.getenv("API_PROVIDER", "gemini").strip().lower()
        self.api_key = os.getenv("API_KEY", "").strip()
        self.api_model_name = os.getenv("API_MODEL_NAME", "gemini-3.5-flash-lite").strip()
        self.api_base_url = os.getenv("API_BASE_URL", "").strip()
        self.cache_dir = PROJECT_ROOT / "data" / "cache"
        self.results_dir = PROJECT_ROOT / "data" / "results"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
