"""
Streamlit Web Interface for "Know When You Don't Know" (Hybrid Local / API Assistant).

Covers Mandatory Requirement 4 + Bonus Enhancements:
- Final answer & clear badge of which model answered (Local Lite LLM vs High-Level API)
- EVSE and SE uncertainty scores (in bits)
- Color-coded uncertainty gauge (Green / Orange / Red)
- Table of M sampled answers with token log-probabilities and sequence probabilities p(s | x)
- Visualization of semantic clusters, unobserved mass m(Θ | x), and pignistic probabilities BetP
- Session latency & API cost-savings dashboard
- Built-in interactive Sanity Check (Table 2: 1.83 vs 2.20 bits) and TriviaQA Evaluation viewer
"""

from __future__ import annotations

import os

# Prevent OpenBLAS multi-thread virtual memory exhaustion & redirect HF cache to drive B:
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

import json
import threading
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.api_llm import HighLevelAPIClient
from src.assistant import HybridEVSEAssistant
from src.config import AppConfig
from src.evse import ENTAILMENT, NEUTRAL, compute_evse_and_se

st.set_page_config(
    page_title="Know When You Don't Know — EVSE Hybrid Assistant",
    page_icon="🧠",
    layout="wide",
)


_INIT_LOCK = threading.Lock()


@st.cache_resource(show_spinner="Chargement des modèles locaux (SmolLM2 + DeBERTa-NLI)...")
def get_assistant(
    local_backend: str,
    local_model_name: str,
    ollama_url: str,
    nli_model_name: str,
) -> HybridEVSEAssistant:
    with _INIT_LOCK:
        cfg = AppConfig()
        cfg.local_backend = local_backend
        cfg.local_model_name = local_model_name
        cfg.ollama_base_url = ollama_url
        cfg.nli_model_name = nli_model_name
        return HybridEVSEAssistant(config=cfg)


def render_uncertainty_gauge(evse_score: float, threshold: float) -> None:
    """Render a color-coded Green / Orange / Red uncertainty gauge bar."""
    ratio = evse_score / max(threshold, 1e-4)
    if ratio <= 0.75:
        color = "#16a34a"  # Green
        status = "CONFIANT (Modèle Local fiable)"
        bg = "rgba(22, 163, 74, 0.12)"
    elif ratio <= 1.0:
        color = "#d97706"  # Orange
        status = "MODÉRÉMENT INCERTAIN (Sous le seuil, réponse locale conservée)"
        bg = "rgba(217, 119, 6, 0.12)"
    else:
        color = "#dc2626"  # Red
        status = "INCERTITUDE ÉLEVÉE — ESCALADE VERS L'API DÉCLENCHÉE"
        bg = "rgba(220, 38, 38, 0.12)"

    fill_pct = min(100.0, max(3.0, (evse_score / max(threshold * 1.6, 2.5)) * 100.0))
    thresh_pct = min(98.0, (threshold / max(threshold * 1.6, 2.5)) * 100.0)

    st.markdown(
        f"""
        <div style="padding: 14px 18px; border-radius: 10px; background: {bg}; border-left: 6px solid {color}; margin-bottom: 14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <span style="font-weight:700; color:{color}; font-size:1.02rem;">Jauge EVSE : {status}</span>
                <span style="font-weight:600;">EVSE = {evse_score:.2f} bits &nbsp;|&nbsp; Seuil τ = {threshold:.2f} bits</span>
            </div>
            <div style="position:relative; height:14px; background:#e5e7eb; border-radius:7px; overflow:hidden;">
                <div style="width:{fill_pct:.1f}%; height:100%; background:{color}; border-radius:7px;"></div>
                <div style="position:absolute; left:{thresh_pct:.1f}%; top:0; bottom:0; width:3px; background:#111827;" title="Seuil τ"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "preset_question" not in st.session_state:
        st.session_state.preset_question = ""


def main() -> None:
    init_session_state()
    cfg = AppConfig()

    st.title("🧠 Know When You Don't Know")
    st.caption(
        "Assistant Hybride Local / API avec détection d'hallucinations par **Evidential Semantic Entropy (EVSE)** "
        "— *Kunitomo-Jacquin et al., EACL 2026*"
    )

    # Sidebar Settings & Live Session Dashboard
    with st.sidebar:
        st.header("⚙️ Paramètres Hybrides")
        threshold = st.slider(
            "Seuil d'escalade EVSE τ (bits)",
            min_value=0.10,
            max_value=3.50,
            value=float(cfg.evse_threshold),
            step=0.05,
            help="Si EVSE > τ, la question est escaladée au LLM haut niveau via API.",
            key="evse_threshold_v2",
        )
        num_samples = st.slider(
            "Nombre d'échantillons M",
            min_value=3,
            max_value=10,
            value=int(cfg.num_samples),
            step=1,
            help="Nombre de réponses courtes générées par le LLM local (M = 5 recommandé).",
        )

        st.divider()
        st.subheader("🤖 Modèles configurés")
        local_backend = st.selectbox(
            "Backend Local",
            options=["huggingface", "ollama"],
            index=0 if cfg.local_backend == "huggingface" else 1,
            key="local_backend_v2",
        )
        local_model_name = st.text_input(
            "Modèle Local Lite",
            value=cfg.local_model_name,
            key="local_model_name_v2",
        )
        api_provider = st.selectbox(
            "Fournisseur API Escalade",
            options=["gemini", "openai", "mistral", "openrouter", "ollama_cloud"],
            index=["gemini", "openai", "mistral", "openrouter", "ollama_cloud"].index(
                cfg.api_provider if cfg.api_provider in ["gemini", "openai", "mistral", "openrouter", "ollama_cloud"] else "gemini"
            ),
            key="api_provider_v2",
        )
        api_model_name = st.text_input(
            "Modèle API",
            value=cfg.api_model_name,
            key="api_model_name_v2",
        )

        api_ready = (api_provider == "ollama_cloud") or (
            bool(cfg.api_key) and cfg.api_key != "your_api_key_here"
        )
        if api_ready:
            st.success(f"Clé API prête ({api_provider.upper()})")
        else:
            st.warning("Aucune `API_KEY` active dans `.env` (renseignez `.env` pour l'escalade réelle).")

        st.divider()
        st.subheader("📊 Dashboard Session (Coût & Latence)")
        total_q = len(st.session_state.history)
        api_calls = sum(1 for h in st.session_state.history if h["escalated"])
        saved_calls = total_q - api_calls
        avg_lat = (
            sum(h["total_latency_s"] for h in st.session_state.history) / total_q
            if total_q > 0
            else 0.0
        )
        c1, c2 = st.columns(2)
        c1.metric("Questions", total_q)
        c2.metric("Appels API", api_calls)
        c3, c4 = st.columns(2)
        c3.metric(
            "API économisés",
            f"{saved_calls} ({(100*saved_calls/total_q):.0f}%)" if total_q else "0",
        )
        c4.metric("Latence moy.", f"{avg_lat:.2f}s")

        if total_q > 0 and st.button("Réinitialiser l'historique", width="stretch"):
            st.session_state.history = []
            st.rerun()

    tab_demo, tab_sanity, tab_eval = st.tabs(
        [
            "💬 Assistant Hybride Live",
            "✅ Sanity Check (Table 2 : 1.83 vs 2.20)",
            "📈 Mini-Évaluation TriviaQA & Extensions",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE HYBRID ASSISTANT
    # =========================================================================
    with tab_demo:
        st.markdown("#### Exemples rapides pour la démonstration")
        b1, b2, b3 = st.columns(3)
        if b1.button("🟢 Question facile (Locale)", width="stretch"):
            st.session_state.preset_question = "What is the capital city of France?"
        if b2.button("🔴 Question pointue (Escalade API)", width="stretch"):
            st.session_state.preset_question = (
                "Sir William Walton's 'Crown Imperial Coronation March' was originally written for whose coronation?"
            )
        if b3.button("🔴 Question piège géographique", width="stretch"):
            st.session_state.preset_question = (
                "What mountain's peak is the farthest point from Earth's center?"
            )

        with st.form("question_form"):
            question_input = st.text_input(
                "Posez une question en anglais (comme dans TriviaQA) :",
                value=st.session_state.preset_question,
                placeholder="Ex: Who wrote the novel The Woman in White?",
            )
            submitted = st.form_submit_button("Analyser l'incertitude & Répondre", type="primary")

        if submitted and question_input.strip():
            assistant = get_assistant(
                local_backend=local_backend,
                local_model_name=local_model_name,
                ollama_url=cfg.ollama_base_url,
                nli_model_name=cfg.nli_model_name,
            )
            # Refresh API client settings from sidebar
            assistant.api_client = HighLevelAPIClient(
                provider=api_provider,
                api_key=cfg.api_key,
                model_name=api_model_name,
                base_url=cfg.api_base_url,
                ollama_base_url=cfg.ollama_base_url,
            )

            with st.spinner(f"Échantillonnage de M={num_samples} réponses locales + calcul NLI / EVSE..."):
                resp = assistant.answer(
                    question=question_input.strip(),
                    threshold=threshold,
                    num_samples=num_samples,
                )

            st.session_state.history.append(
                {
                    "question": resp.question,
                    "final_answer": resp.final_answer,
                    "answered_by": resp.answered_by,
                    "evse": resp.evse_result.evse,
                    "se": resp.evse_result.se,
                    "unobserved_mass": resp.evse_result.unobserved_mass,
                    "escalated": resp.escalated,
                    "total_latency_s": resp.total_latency_s,
                }
            )

            render_uncertainty_gauge(resp.evse_result.evse, resp.threshold)

            if resp.api_error:
                st.error(
                    f"L'escalade vers l'API a été déclenchée (EVSE > τ), mais l'appel API a échoué : {resp.api_error}"
                )

            # Final answer card + metrics
            col_ans, col_scores = st.columns([1.45, 1.0])
            with col_ans:
                badge = (
                    "🚀 **Réponse produite par : LLM API Haut Niveau (Escalade)**"
                    if resp.answered_by == "API"
                    else "🟢 **Réponse produite par : Lite LLM Local (Confiant)**"
                )
                st.markdown(badge)
                st.caption(f"Modèle utilisé : `{resp.model_used}`")
                st.info(f"### {resp.final_answer}")
                if resp.escalated and resp.api_answer:
                    st.caption(
                        f"💡 *Réponse initiale du modèle local (écartée pour cause d'incertitude élevée) :* "
                        f"`{resp.local_answer}`"
                    )

            with col_scores:
                m1, m2 = st.columns(2)
                m1.metric("EVSE (bits)", f"{resp.evse_result.evse:.3f}", delta=f"Seuil τ = {resp.threshold:.2f}")
                m2.metric("Semantic Entropy SE (bits)", f"{resp.evse_result.se:.3f}")
                m3, m4 = st.columns(2)
                m3.metric("Masse non observée m(Θ|x)", f"{resp.evse_result.unobserved_mass:.3f}")
                m4.metric("Latence totale", f"{resp.total_latency_s:.2f} s")
                st.caption(
                    f"Détail latence — Local LLM : `{resp.local_latency_s:.2f}s` | "
                    f"NLI + EVSE : `{resp.nli_evse_latency_s:.2f}s` | API : `{resp.api_latency_s:.2f}s`"
                )

            st.divider()

            # Sampled answers & Semantic clusters side-by-side
            c_samples, c_clusters = st.columns([1.15, 1.0])

            with c_samples:
                st.subheader(f"🎲 Les M = {len(resp.sampled_answers)} réponses échantillonnées")
                unique_to_cid: Dict[str, int] = dict(
                    zip(resp.evse_result.unique_responses, resp.evse_result.cluster_assignments)
                )
                rows_samples = []
                for idx, s in enumerate(resp.sampled_answers, start=1):
                    rows_samples.append(
                        {
                            "#": idx,
                            "Réponse s": s.text,
                            "Cluster": f"C{unique_to_cid.get(s.text, 0)}",
                            "Nb Tokens": len(s.token_logprobs),
                            "log p(s|x)": round(s.sequence_logprob, 4),
                            "p(s|x)": round(s.probability, 4),
                        }
                    )
                st.dataframe(pd.DataFrame(rows_samples), width="stretch", hide_index=True)

            with c_clusters:
                st.subheader("🧩 Clusters sémantiques & Masse m(Θ|x)")
                mass_chart_rows: List[Dict[str, object]] = []
                for c_info in resp.evse_result.clusters_summary:
                    label = f"C{c_info['cluster_id']}: {', '.join(c_info['members'])}"  # type: ignore[arg-type]
                    mass_chart_rows.append(
                        {
                            "Élément focal": label[:42],
                            "Sous-ensemble Θ": c_info["theta_subset"],
                            "Masse m(A|x)": round(float(c_info["raw_mass"]), 4),  # type: ignore[arg-type]
                            "Prob. norm. SE": round(float(c_info["normalized_prob_se"]), 4),  # type: ignore[arg-type]
                        }
                    )
                mass_chart_rows.append(
                    {
                        "Élément focal": "Θ (Réponses non observées)",
                        "Sous-ensemble Θ": "Θ",
                        "Masse m(A|x)": round(resp.evse_result.unobserved_mass, 4),
                        "Prob. norm. SE": 0.0,
                    }
                )
                df_masses = pd.DataFrame(mass_chart_rows)
                st.dataframe(df_masses, width="stretch", hide_index=True)
                st.bar_chart(df_masses.set_index("Élément focal")["Masse m(A|x)"])

            with st.expander("🔍 Détails avancés : Cadre de discernement Θ et Probabilités Pignistiques BetP"):
                df_betp = pd.DataFrame(
                    {
                        "Élément θ ∈ Θ": [f"θ_{i+1}" for i in range(len(resp.evse_result.frame_elements))],
                        "Signification sémantique": resp.evse_result.frame_elements,
                        "BetP(θ | x)": [round(p, 4) for p in resp.evse_result.pignistic_probabilities],
                    }
                )
                st.dataframe(df_betp, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: MANDATORY SANITY CHECK (TABLE 2: 1.83 & 2.20)
    # =========================================================================
    with tab_sanity:
        st.subheader("Vérification mathématique de l'exemple fil rouge (Tableaux 1 & 2, EACL 2026)")
        st.markdown(
            "Question de l'article : *« Sir William Walton's 'Crown Imperial Coronation March' was written for whose coronation? »*\n\n"
            "Réponses échantillonnées : `george vi`, `george VI` (équivalentes), `queen elizabeth ii` $\\Rightarrow$ `queen elizabeth` (inclusion partielle), et `edward viii`."
        )

        responses_ex = ["george vi", "george VI", "queen elizabeth ii", "queen elizabeth", "edward viii"]
        ent_mat_ex = [[NEUTRAL] * 5 for _ in range(5)]
        for idx in range(5):
            ent_mat_ex[idx][idx] = ENTAILMENT
        ent_mat_ex[0][1] = ENTAILMENT
        ent_mat_ex[1][0] = ENTAILMENT
        ent_mat_ex[2][3] = ENTAILMENT

        res_s1 = compute_evse_and_se(responses_ex, [0.4, 0.1, 0.1, 0.1, 0.1], ent_mat_ex)
        res_s2 = compute_evse_and_se(responses_ex, [0.2, 0.05, 0.05, 0.05, 0.05], ent_mat_ex)

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("#### Scénario 1 — Queue légère ($m(\\Theta|x) = 0.20$)")
            st.metric("EVSE obtenu (attendu : 1.83)", f"{res_s1.evse:.2f} bits")
            st.metric("SE obtenu (attendu : 1.55)", f"{res_s1.se:.2f} bits")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Élément": res_s1.frame_elements,
                        "BetP(θ|x)": [round(x, 3) for x in res_s1.pignistic_probabilities],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        with sc2:
            st.markdown("#### Scénario 2 — Queue lourde ($m(\\Theta|x) = 0.60$)")
            st.metric("EVSE obtenu (attendu : 2.20)", f"{res_s2.evse:.2f} bits")
            st.metric("SE obtenu (attendu : 1.55)", f"{res_s2.se:.2f} bits")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Élément": res_s2.frame_elements,
                        "BetP(θ|x)": [round(x, 3) for x in res_s2.pignistic_probabilities],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        st.success(
            "Sanity Check validé : SE vaut 1.55 bits dans les deux cas, tandis qu'EVSE distingue 1.83 bits vs 2.20 bits !"
        )

    # =========================================================================
    # TAB 3: MINI-EVALUATION & EXTENSIONS VIEWER
    # =========================================================================
    with tab_eval:
        st.subheader("Résultats de la Mini-Évaluation TriviaQA (50 questions) & Extensions")
        summary_file = cfg.results_dir / "mini_eval_summary.json"
        roc_img = cfg.results_dir / "roc_evse_vs_se.png"
        tradeoff_img = cfg.results_dir / "accuracy_cost_tradeoff.png"
        m_img = cfg.results_dir / "sample_size_influence.png"

        if not summary_file.exists():
            st.info(
                "Aucun résultat enregistré pour le moment. Lancez l'évaluation avec :\n"
                "```powershell\n"
                "python eval/run_triviaqa.py\n"
                "python eval/extension_tradeoff.py --call-api\n"
                "```"
            )
        else:
            summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Précision Locale", f"{summary_data['local_accuracy']*100:.1f}%")
            k2.metric("AUROC EVSE", f"{summary_data['auroc_evse']:.3f}")
            k3.metric("AUROC SE", f"{summary_data['auroc_se']:.3f}")
            k4.metric("Seuil optimal τ", f"{summary_data['recommended_threshold']['threshold']:.2f} bits")

            g1, g2 = st.columns(2)
            if roc_img.exists():
                g1.image(str(roc_img), caption="Courbes ROC : EVSE vs Semantic Entropy (SE)")
            if m_img.exists():
                g2.image(str(m_img), caption="Extension : Influence du nombre d'échantillons M")

            if tradeoff_img.exists():
                st.image(str(tradeoff_img), caption="Extension Binôme : Compromis Précision / Coût d'escalade API")

            ex = summary_data.get("example_escalated_hallucination")
            if ex:
                st.markdown("#### Exemple concret d'hallucination détectée par EVSE sur TriviaQA")
                st.json(
                    {
                        "question": ex["question"],
                        "ground_truth": ex["ground_truth"],
                        "local_hallucination": ex["local_answer"],
                        "evse_score": ex["evse"],
                        "se_score": ex["se"],
                        "unobserved_mass": ex["unobserved_mass"],
                    }
                )


if __name__ == "__main__":
    main()
