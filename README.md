# Know When You Don't Know — Hybrid Local / API Assistant with EVSE

**Final Project — Generative AI (`MESIIN594526`)**  
ESILV, Graduate School of Engineering — Pôle Léonard de Vinci

---

## Team & TD Group

- **Student 1:** Ahmed Alouane
- **Student 2:** `[Prénom NOM du binôme]`
- **TD Group:** `[Votre Groupe de TD, ex: CDOF1]` *(both members from the same TD group)*

---

## Project Overview

Large Language Models always produce fluent answers—even when they lack reliable factual knowledge, leading to **hallucinations**. Based on **Kunitomo-Jacquin et al. (EACL 2026)** (*"Evidential Semantic Entropy for LLM Uncertainty Quantification"*), this project builds a cost-efficient **hybrid assistant**:

1. **Local Lite LLM (`1B–8B`):** Samples $M = 5$ short answers locally and extracts token-level log-probabilities ($p(s \mid x) = \prod_t p(t \mid t_{<t}, x)$).
2. **Semantic Clustering & Inclusion Hierarchy (`microsoft/deberta-large-mnli`):** Groups semantically equivalent answers (e.g., `"george vi"` / `"george VI"`) and detects partial-ignorance entailments between vague and specific answers (e.g., `"queen elizabeth ii"` $\Rightarrow$ `"queen elizabeth"`).
3. **Evidential Semantic Entropy (`EVSE`) & Classical `SE`:** Allocates observed probabilities to focal subsets of the frame of discernment $\Theta$, assigns unobserved tail probability $m(\Theta \mid x) = 1 - \sum_{s \in S_{\text{obs}}} p(s \mid x)$ to total ignorance, transforms masses into the Pignistic probability distribution $\text{BetP}_m$, and computes Jousselme's entropy in bits.
4. **Selective API Escalation:**
   - If $\text{EVSE}(x) \le \tau$ (**confident**) $\rightarrow$ returns the local answer immediately (`0` API cost).
   - If $\text{EVSE}(x) > \tau$ (**uncertain**) $\rightarrow$ escalates the question to a high-level LLM via API (Gemini, Mistral, OpenAI, OpenRouter, or Ollama Cloud).

---

## Repository Structure

```text
.
├── .env.example                  # Environment variable template (copy to .env)
├── .gitignore                    # Excludes .env, caches, virtualenvs
├── README.md                     # Setup guide, demo instructions & GenAI Statement
├── requirements.txt              # Python dependencies
├── app.py                        # Streamlit web UI (gauge, clusters, m(Θ|x), cost dashboard)
├── cli.py                        # Command-line interactive interface
├── src/
│   ├── config.py                 # Central settings loaded from .env
│   ├── evse.py                   # EVSE (Steps 2–5), Pignistic BetP & Classical SE (in bits)
│   ├── nli_clustering.py         # Batched DeBERTa-large-MNLI entailment matrix builder
│   ├── local_llm.py              # Ollama & HuggingFace local LLM wrappers with log-probs
│   ├── api_llm.py                # High-level API client (Gemini, OpenAI, Mistral, OpenRouter)
│   └── assistant.py              # End-to-end Hybrid EVSE Assistant pipeline
├── eval/
│   ├── run_triviaqa.py           # 50-question TriviaQA evaluation, caching, AUROC & ROC plot
│   └── extension_tradeoff.py     # Team Extensions: Accuracy/Cost trade-off, Sample size M, LLM Judge
├── tests/
│   └── test_sanity_check.py      # Unit test reproducing Table 1 & Table 2 (1.55 / 1.83 / 2.20 bits)
└── report/
    └── technical_report_template.md  # Structured 2–3 page technical report template
```

---

## Setup & Installation

### 1. Create and activate a Python 3.11+ virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

*(On macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### 2. Prepare the Local Lite LLM (Ollama recommended)

Install [Ollama](https://ollama.com/) (>= `0.12` for token `logprobs` support) and pull a lightweight 1B–8B model:

```powershell
ollama pull llama3.2:3b
# or use an already installed model such as llama3.1:latest
```

*(Alternative: set `LOCAL_BACKEND=huggingface` and `LOCAL_MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct` in `.env` to run purely through Hugging Face `transformers`.)*

### 3. Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` (which is ignored by `.gitignore`) and add your API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```ini
LOCAL_BACKEND=ollama
LOCAL_MODEL_NAME=llama3.2:3b
NLI_MODEL_NAME=microsoft/deberta-large-mnli
NUM_SAMPLES=5
EVSE_THRESHOLD=1.65

API_PROVIDER=gemini
API_KEY=your_real_api_key_here
API_MODEL_NAME=gemini-3.5-flash-lite
```

---

## Running the Project & Demo

### 1. Mandatory Sanity Check (`1.83` and `2.20` bits)

Verify the exact numerical reproduction of Table 1 & Table 2 from Kunitomo-Jacquin et al. (EACL 2026) before running any LLM:

```powershell
pytest tests/test_sanity_check.py -v
# or directly:
python tests/test_sanity_check.py
```

Expected output:
- **Scenario 1** ($m(\Theta \mid x) = 0.2$): `SE = 1.55 bits`, **`EVSE = 1.83 bits`**
- **Scenario 2** ($m(\Theta \mid x) = 0.6$): `SE = 1.55 bits`, **`EVSE = 2.20 bits`**

### 2. Mini-Evaluation on 50 TriviaQA Questions

Samples $M = 5$ answers per question, caches them incrementally in `data/cache/`, computes EVSE & SE AUROC, selects the optimal threshold $\tau$ via Youden's $J$ statistic, and plots `data/results/roc_evse_vs_se.png`:

```powershell
python eval/run_triviaqa.py --num-questions 50 --num-samples 5
```

*(Tip: Once cached, re-run instantly without re-querying the LLM via `python eval/run_triviaqa.py --recompute-only`.)*

### 3. Team Extension (Accuracy / Cost Trade-Off & Sample Size $M$)

```powershell
# With live High-Level API escalation (cached in data/cache/triviaqa_api_answers.json):
python eval/extension_tradeoff.py --call-api

# Optional additional comparison with API LLM-as-a-Judge:
python eval/extension_tradeoff.py --call-api --with-llm-judge
```

Outputs CSV tables and plots in `data/results/` (`accuracy_cost_tradeoff.png`, `sample_size_influence.png`, `extension_tradeoff_table.csv`).

### 4. Launch the Live Demo Interface

**Web UI (Streamlit — recommended for the TD live demo):**
```powershell
streamlit run app.py
```

**Terminal CLI:**
```powershell
python cli.py "What is the capital of France?"
```

---

## Generative AI Usage Statement

In accordance with the `MESIIN594526` Generative AI course transparency policy, our team explicitly declares the use of Generative AI tools during the development of this project:

- **Tool / Model Used:** Google Antigravity (powered by Gemini).
- **Purposes of Use:**
  - **Code Generation & Modular Architecture:** Assisted in generating and structuring the Python modules (`src/`, `eval/`, `tests/`, and the Streamlit interface `app.py`), adapting the official EACL 2026 repository (`https://github.com/lucieK-J/EvidentialSemanticEntropy`) into a clean hybrid Local/API assistant.
  - **Paper Understanding & Mathematical Verification:** Clarified Dempster-Shafer frame construction (closed-world filling nodes and tail ignorance mass $m(\Theta \mid x)$), Pignistic probability transformation, and Table 2 sanity check reproduction (`1.83` and `2.20` bits).
  - **Documentation & Debugging:** Assisted in drafting setup documentation, report structure, and handling hardware edge cases (Ollama CUDA/CPU fallback and batched DeBERTa NLI inference).
- **Team Responsibility & Verification:** Both team members reviewed, executed, and validated the codebase, ran the experimental evaluations on TriviaQA, analyzed the AUROC and cost/accuracy trade-off results, and prepared the technical analysis and live demonstration.
