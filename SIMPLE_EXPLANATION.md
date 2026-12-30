# Simple Project Guide — *Know When You Don't Know* (EVSE)

This document explains the entire project **as simply as possible**, without heavy jargon, so anyone can understand how it works in 5 minutes and explain it clearly during the live demo.

---

## 1. The Main Idea in One Sentence

Imagine **a small, free AI assistant running on your own laptop**:
- When you ask an **easy question**, it is confident $\rightarrow$ **it answers by itself** (fast and **\$0 cost**).
- When you ask a **hard question**, it detects on its own that it might make up a wrong answer (*hallucinate*) $\rightarrow$ **it automatically forwards the question to a big expert AI in the cloud (Google Gemini API)**.

That is the entire goal of the project: **"Know When You Don't Know."**

---

## 2. Why Do Normal LLMs Hallucinate?

A standard Large Language Model (LLM) is trained to **always produce a fluent sentence**, even when it does not know the fact. Instead of saying *"I don't know"*, it confidently invents a wrong king, date, or city. This is called a **hallucination**.

Our goal is to compute a **doubt / uncertainty score** (called **EVSE**) *before* showing the local model's answer to the user.

---

## 3. How Our Uncertainty Score (EVSE) Works in 5 Simple Steps

Whenever the user asks a question $x$:

### Step 1 — Ask the small local model 5 times (`M = 5`)
Instead of generating just **1** answer, our small local LLM (`SmolLM2-135M-Instruct`) samples **5 short answers**.
For each answer $s$, we also extract the **exact probability $p(s \mid x)$** by multiplying the probability of every generated token, including the end-of-sequence (`EOS`) token.

* **When the model really knows:** it answers *"Paris"* 5 times with high probability (e.g., `0.80`).
* **When the model is guessing:** it gives different answers or answers with tiny probabilities (e.g., `0.001`).

---

### Step 2 — Group answers with the same meaning (NLI Model)
Sometimes the model writes `"george vi"` and `"King George VI"`. Different words, **exact same meaning**!
A small local Natural Language Inference model (**DeBERTa NLI**) compares pairs of answers:
1. **Same meaning** (`"george vi"` $\Leftrightarrow$ `"george VI"`) $\rightarrow$ merged into the **same semantic cluster**, and their probabilities are added together.
2. **Vague vs. specific meaning** (`"queen elizabeth"` is vaguer than `"queen elizabeth ii"`) $\rightarrow$ EVSE keeps this partial-inclusion link instead of blindly mixing or separating them.

---

### Step 3 — Measure the "Unknown": everything the model did NOT say
This is **the core insight of the EACL 2026 research paper**!

Suppose the 5 sampled answers have probabilities that add up to only `0.40` (40%). Where did the remaining **60% (`0.60`)** go?
It belongs to **all the other possible answers** the model *could* have generated if we had sampled 1,000 times instead of 5!
We call this remaining probability the **unobserved mass** (total ignorance):
$$m(\Theta \mid x) = 1 - \sum_{s \in S_{\text{obs}}} p(s \mid x)$$

---

### Step 4 — Why `EVSE` Is Smarter Than Classical Semantic Entropy (`SE`)

Look at the running example from Table 1 & Table 2 of the paper (**verified in Tab 2 of our app**):

| Scenario | Total probability of observed answers | Unobserved mass $m(\Theta \mid x)$ | Classical **SE** | Our **EVSE** |
| :--- | :---: | :---: | :---: | :---: |
| **Scenario 1** (fairly confident) | 80% (`0.8`) | **20% (`0.2`)** | `1.55 bits` | **`1.83 bits`** |
| **Scenario 2** (very uncertain) | 40% (`0.4`) | **60% (`0.6`)** | `1.55 bits` ❌ *(blind!)* | **`2.20 bits`** ✅ *(catches the doubt!)* |

* **Why does classical `SE` fail?** Because `SE` re-normalizes the observed answers so they always sum to 100%. It **completely throws away the unobserved mass**! Even if the local model outputs a random guess with probability `0.001`, if its 5 samples share a similar meaning, `SE` can report `0.00 bits` (fake certainty!).
* **Why does `EVSE` succeed?** Using Evidence Theory (*Dempster-Shafer*), `EVSE` spreads the unobserved mass across all possibilities (*Pignistic probability* $\text{BetP}$) and computes the Shannon entropy in bits ($\log_2$). More unobserved mass or more disagreement $\rightarrow$ higher `EVSE`!

---

### Step 5 — The Escalation Decision (Threshold $\tau$)
Finally, we compare `EVSE` against our **escalation threshold $\tau$** (default `1.25 bits`, adjustable live in the sidebar):

* **If `EVSE <= 1.25` (Green / Orange Gauge):** the local model is confident $\rightarrow$ return the **Local answer** (`0` API cost).
* **If `EVSE > 1.25` (Red Gauge):** the local model is uncertain $\rightarrow$ escalate the question to **Google Gemini (`gemini-3.5-flash-lite`)** via API and return Gemini's answer!

---

## 4. What Each File Does (In 1 Simple Line)

* **`app.py`** : The interactive Streamlit web UI (green/orange/red gauge, sampled answers table, cluster mass chart, and API cost-savings dashboard).
* **`cli.py`** : Simple terminal interface to test questions from the command line.
* **`src/local_llm.py`** : Runs the small local LLM 5 times and extracts exact token log-probabilities.
* **`src/nli_clustering.py`** : Runs the local DeBERTa NLI model to check which answers mean the same thing or entail one another.
* **`src/evse.py`** : The math core computing `SE`, unobserved mass $m(\Theta \mid x)$, Pignistic probabilities $\text{BetP}$, and `EVSE` in bits.
* **`src/api_llm.py`** : Sends uncertain questions to the high-level API LLM (**Gemini** / OpenAI / Mistral / OpenRouter) using the secret key in `.env`.
* **`src/assistant.py`** : Connects everything together (`Local LLM -> NLI -> EVSE -> Local Answer or API Escalation`).
* **`tests/test_sanity_check.py`** : Unit test proving our code reproduces `1.55`, `1.83`, and `2.20` bits from the EACL 2026 paper.
* **`eval/run_triviaqa.py`** : Evaluates the local model on **50 TriviaQA questions** (with disk caching), computes **AUROC**, and finds the best threshold $\tau^*$.
* **`eval/extension_tradeoff.py`** : **Team Extension** — measures how many API calls are saved (%) vs. total accuracy across all thresholds $\tau$, plus the effect of sample size $M$.

---

## 5. Top 4 Questions the Professor May Ask During the Demo (With Simple Answers)

1. **"What is the main difference between classical SE and EVSE?"**  
   $\rightarrow$ *"Classical SE normalizes observed cluster probabilities to 1, so it completely ignores unobserved answers. EVSE uses Dempster-Shafer Evidence Theory to keep both the unobserved probability mass $m(\Theta \mid x) = 1 - \sum p(s \mid x)$ (total ignorance) and entailment links between vague and specific answers (partial ignorance)."*

2. **"Why do you include the End-Of-Sequence (`EOS`) token in $p(s \mid x)$?"**  
   $\rightarrow$ *"Without `EOS`, incomplete prefixes would have artificially high probabilities and the probabilities over all complete sequences would not form a proper distribution summing to 1. Including `EOS` ensures $1 - \sum p(s \mid x)$ accurately measures the probability of unobserved complete answers."*

3. **"What happens if the model samples the exact same word `'Paris'` 5 times with probability `0.80`?"**  
   $\rightarrow$ *"We do NOT add $5 \times 0.80 = 4.0$. In the paper, $S_{\text{obs}}$ is the set of unique observed sequences ($|S_{\text{obs}}| \le M$). Each unique sequence is counted once (`0.80`), so the remaining unobserved mass is properly $1 - 0.80 = 0.20$."*

4. **"What does AUROC measure in your 50-question TriviaQA evaluation?"**  
   $\rightarrow$ *"AUROC (from 0.5 to 1.0) measures how well EVSE separates wrong local answers from correct ones: `0.5` is random guessing and `1.0` is perfect hallucination detection. A higher AUROC for EVSE than SE shows EVSE is a better trigger for escalating uncertain questions to the API."*
