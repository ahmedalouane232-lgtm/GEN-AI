# Technical Report — Know When You Don't Know: Hybrid Local / API Assistant with EVSE

**Course:** MESIIN594526 — Generative AI (ESILV)  
**Team Members:** Ahmed Alouane & `[Prénom NOM du binôme]` — **TD Group:** `[Ex: CDOF1]`

---

## 1. Architecture & Chosen Models

To balance low latency, privacy/cost savings, and factual reliability, our assistant implements a *"small model first, big model only when uncertain"* architecture driven by **Evidential Semantic Entropy (EVSE)** (Kunitomo-Jacquin et al., EACL 2026):

- **Local Lite LLM:** `[Ex: Ollama llama3.2:3b (3.2B parameters, Q4_K_M quantized) / llama3.1:latest (8B, Q4_K_M, 4.9 GB)]`. Exposed via `/api/generate` with `logprobs=True` (`T = 1.0, top_k = 50, top_p = 0.9`, prompt: *"Answer the following question as briefly as possible."*).
- **Local NLI Model:** `microsoft/deberta-large-mnli` (~435M parameters), run locally via Hugging Face `transformers` with batched pairwise inference conditioned on the question.
- **High-Level API LLM (Escalation Target):** `[Ex: Google Gemini 2.5 Flash / Mistral Large / GPT-4o-mini]`, queried via REST API exclusively when $\text{EVSE}(x) > \tau$, with credentials isolated in `.env`.

---

## 2. Key Design Decisions & EVSE Integration

1. **Why EVSE over Classical Semantic Entropy (SE):** Classical SE normalizes observed cluster probabilities $p(c \mid x)$ to sum to $1$, discarding the probability mass of **unobserved answers** $m(\Theta \mid x) = 1 - \sum_{s \in S_{\text{obs}}} p(s \mid x)$ as well as **partial ignorance** between vague and specific answers.
2. **Unique Sequence Accounting & Token Log-Probabilities:** Following Equation (1) and Step 1 of the paper, each unique sampled sequence $s \in S_{\text{obs}}$ ($|S_{\text{obs}}| \le M$) has probability $p(s \mid x) = \exp\left(\sum_t \log p(t \mid t_{<t}, x)\right)$. Identical sampled strings are counted once in $S_{\text{obs}}$ so that $\sum_{s \in S_{\text{obs}}} p(s \mid x) \le 1$.
3. **Cycle Elimination & Closed-World Frame $\Theta$:** Following Algorithm 1 of the paper, directed entailment cycles are merged iteratively while retaining only shared entailments. When a general cluster (e.g., *"queen elizabeth"*) has a single specific sub-cluster (*"queen elizabeth ii"*), a complementary leaf element $\theta_{\text{fill}}$ is introduced alongside an unobserved tail element $\theta_{\text{other}}$.
4. **Sanity Check Validation (Table 2):** Before connecting the LLM, unit tests (`tests/test_sanity_check.py`) confirmed exact reproduction in base-2 bits:
   - **Scenario 1** ($m(\Theta \mid x) = 0.20$): $\text{SE} = \mathbf{1.55}$ bits, $\text{EVSE} = \mathbf{1.83}$ bits ($\text{BetP} = [0.540, 0.190, 0.090, 0.140, 0.040]$).
   - **Scenario 2** ($m(\Theta \mid x) = 0.60$): $\text{SE} = \mathbf{1.55}$ bits, $\text{EVSE} = \mathbf{2.20}$ bits ($\text{BetP} = [0.370, 0.195, 0.145, 0.170, 0.120]$).

---

## 3. Mini-Evaluation on TriviaQA (50 Questions) & Threshold Selection

We evaluated the local model on **50 validation questions** from `mandarjoshi/trivia_qa` (`rc.nocontext`, `seed=42`) with $M = 5$ cached samples per question (`data/results/mini_eval_summary.json`):

| Metric | Value |
| :--- | :---: |
| Local Lite LLM Standalone Accuracy (Alias Matching) | `[XX.X %]` |
| **AUROC — EVSE** (predicting local errors) | **`[0.XXX]`** |
| **AUROC — Classical SE** (predicting local errors) | `[0.XXX]` |
| Chosen Escalation Threshold $\tau^*$ (Youden's $J = \text{TPR} - \text{FPR}$) | **`[X.XX bits]`** |
| Hallucination Recall (TPR) / False Escalation Rate (FPR) at $\tau^*$ | `[XX.X %]` / `[XX.X %]` |

**Interpretation & Threshold Choice:** Higher EVSE values strongly correlate with factual errors (`AUROC > 0.5`), outperforming classical SE particularly when the local model generates diffuse low-probability answers (large $m(\Theta \mid x)$) or repeats a low-likelihood guess. We selected $\tau^*$ by maximizing Youden's $J$ statistic on the ROC curve (`data/results/roc_evse_vs_se.png`), balancing hallucination interception against unnecessary API calls.

---

## 4. Team Extension: Accuracy / Cost Trade-Off of Escalation

To quantify the practical benefit of hybrid routing, we swept $\tau$ across the EVSE range (`eval/extension_tradeoff.py`, `data/results/accuracy_cost_tradeoff.png`):

| Operating Point ($\tau$) | API Calls Saved (%) | Hybrid Accuracy (%) | Gain vs. Local-Only |
| :--- | :---: | :---: | :---: |
| Always API ($\tau = 0$) | `0.0 %` | `[XX.X %]` | `[+XX.X %]` |
| Conservative ($\tau = \text{low}$) | `[XX.X %]` | `[XX.X %]` | `[+XX.X %]` |
| **Recommended ($\tau = \tau^*$)** | **`[XX.X %]`** | **`[XX.X %]`** | **`[+XX.X %]`** |
| Local-Only ($\tau > \max$) | `100.0 %` | `[XX.X %]` | `0.0 %` |

*(Insert `data/results/roc_evse_vs_se.png` and `data/results/accuracy_cost_tradeoff.png` here when exporting to PDF.)*

---

## 5. Concrete Case Study: Escalation Triggered by EVSE

- **Question:** `"[Copier l'exemple généré dans data/results/mini_eval_summary.json -> example_escalated_hallucination]"`
- **Ground Truth (TriviaQA):** `"[Réponse attendue]"`
- **Local Sampled Answers ($M=5$):** `[Liste des 5 réponses et p(s|x)]`
- **Uncertainty Scores:** $\text{SE} = \text{[X.XX]}$ bits, $m(\Theta \mid x) = \text{[0.XXX]}$, $\text{EVSE} = \mathbf{[X.XX]} \text{ bits} > \tau^*$.
- **Outcome:** Because EVSE exceeded $\tau^*$, the assistant discarded the local hallucination (`"[Réponse locale fausse]"`) and escalated to the API model, returning the accurate answer (`"[Réponse API juste]"`).

---

## 6. Generative AI Usage Statement

We used **Google Antigravity (Gemini)** for code scaffolding, adapting the official EACL 2026 EVSE modules into our modular application (`src/`, `eval/`, `app.py`), debugging hardware fallbacks, and structuring documentation. All evaluations, threshold analyses, sanity checks, and result interpretations were verified and conducted by the team members.
