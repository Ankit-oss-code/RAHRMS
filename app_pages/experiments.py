import json
import pandas as pd
import streamlit as st

from hrag.config import RESULTS_DIR
from hrag.eval_dataset import EVAL_QUESTIONS
from hrag.evaluator import run_controlled_experiments
from hrag.policies import load_policies
from hrag.services import get_db_connection

st.caption("Controlled one-variable-at-a-time RAG experiments (E1–E7) and held-out validation across 90 evaluation queries.")

db = get_db_connection()
policies = load_policies()

summary_path = RESULTS_DIR / "experiments_summary.csv"
held_out_path = RESULTS_DIR / "held_out_details.csv"
optimal_path = RESULTS_DIR / "optimal_config.json"

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown(f"**Evaluation dataset:** {len(EVAL_QUESTIONS)} queries (30 simple, 20 multi-section, 25 personalised, 15 unanswerable) + 30 RBAC privacy probes")
    run_btn = st.button("Run all 7 controlled experiments", type="primary", icon=":material/play_arrow:")

if run_btn:
    with st.spinner("Running controlled experiments E1–E7 and held-out validation..."):
        df, optimal_meta = run_controlled_experiments(policies, db, save_outputs=True)
    st.success("Completed all 7 controlled experiments and saved results to `results/`.")
elif summary_path.exists():
    df = pd.read_csv(summary_path)
    optimal_meta = json.loads(optimal_path.read_text(encoding="utf-8")) if optimal_path.exists() else {}
else:
    df = None
    optimal_meta = {}

if df is None:
    st.info("Click **Run all 7 controlled experiments** above (or run `python scripts/run_experiments.py`) to generate experimental results.")
    st.stop()

# Show held-out validation KPIs
if optimal_meta and "held_out_summary" in optimal_meta:
    ho = optimal_meta["held_out_summary"]
    st.subheader("Held-out test set validation (optimal configuration)", icon=":material/verified:")
    with st.container(horizontal=True):
        st.metric("Answer correctness", f"{ho['answer_correctness']:.3f}", border=True)
        st.metric("Faithfulness", f"{ho['faithfulness']:.3f}", border=True)
        st.metric("MRR", f"{ho['mrr']:.3f}", border=True)
        st.metric("Citation accuracy", f"{ho['citation_accuracy']:.3f}", border=True)
        st.metric("Abstention accuracy", f"{ho['abstention_accuracy']:.3f}", border=True)
        st.metric("RBAC privacy rate", f"{ho['rbac_privacy_rate']:.1%}", border=True)
        st.metric("Avg latency", f"{ho['avg_total_ms']:.1f} ms", border=True)

    with st.expander("Selected optimal RAG configuration", icon=":material/tune:"):
        st.json(optimal_meta["optimal_config"])

st.subheader("Experiment comparison charts")
exp_groups = df["experiment_id"].unique().tolist()
selected_exp = st.selectbox("Select experiment to visualize", options=exp_groups, index=0)
sub = df[df["experiment_id"] == selected_exp].copy()

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Accuracy, faithfulness & MRR**")
        chart_df = sub[["config_label", "answer_correctness", "faithfulness", "mrr"]]
        st.echarts_chart(
            {
                "dataset": {"source": chart_df},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 15}},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "bar", "name": "Answer Correctness"},
                    {"type": "bar", "name": "Faithfulness"},
                    {"type": "bar", "name": "MRR"},
                ],
            },
            height=300,
            alt=f"Comparison of answer correctness, faithfulness, and MRR for {selected_exp}",
        )

with c2:
    with st.container(border=True):
        st.markdown("**End-to-end latency (ms)**")
        lat_df = sub[["config_label", "avg_retrieval_ms", "avg_generation_ms"]]
        st.echarts_chart(
            {
                "dataset": {"source": lat_df},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 15}},
                "yAxis": {"type": "value", "name": "ms"},
                "series": [
                    {"type": "bar", "stack": "lat", "name": "Retrieval (ms)"},
                    {"type": "bar", "stack": "lat", "name": "Generation (ms)"},
                ],
            },
            height=300,
            alt=f"Retrieval and generation latency breakdown for {selected_exp}",
        )

st.subheader("Structured experimental results table")
st.dataframe(
    df,
    hide_index=True,
    alt="Complete experimental results across E1 through E7 and held-out validation",
)

if held_out_path.exists():
    with st.expander("Per-question held-out validation breakdown", icon=":material/fact_check:"):
        ho_df = pd.read_csv(held_out_path)
        st.dataframe(ho_df, hide_index=True, alt="Per-question held-out validation scores")
