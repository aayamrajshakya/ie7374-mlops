"""Streamlit dashboard for financial sentiment monitoring and Evidently AI drift reports."""

import streamlit as st

from monitor import (
    SIMULATED_DRIFT_HEADLINES,
    build_scored_dataframe,
    fetch_live_news,
    load_reference_data,
    run_drift_report,
)

st.set_page_config(page_title="Sentiment Drift Monitor", layout="wide")

st.sidebar.title("Settings")
simulate_drift = st.sidebar.checkbox(
    "Use sample bearish headlines",
    value=False,
    help="Score a sample set of negative headlines instead of live Finnhub news to test drift detection.",
)
tickers = st.sidebar.multiselect(
    "Tickers",
    ["NVDA", "MSFT", "AAPL", "TSLA", "AMZN"],
    default=["NVDA", "MSFT", "AAPL"],
    disabled=simulate_drift,
)

st.title("Financial Sentiment Drift Monitor")
st.caption("Compares live Finnhub headlines against the baseline dataset using Evidently AI.")

if st.button("Run Drift Check", type="primary"):
    with st.spinner("Scoring headlines and building Evidently report..."):
        ref_df = load_reference_data()
        if simulate_drift:
            cur_df = build_scored_dataframe(SIMULATED_DRIFT_HEADLINES)
        else:
            cur_df = fetch_live_news(tickers)

        if cur_df.empty:
            st.error("No headlines found for the selected tickers.")
        else:
            report_path = run_drift_report(ref_df, cur_df)
            st.session_state["ref_df"] = ref_df
            st.session_state["cur_df"] = cur_df
            st.session_state["report_html"] = report_path.read_text(encoding="utf-8")

if "cur_df" in st.session_state:
    ref_df = st.session_state["ref_df"]
    cur_df = st.session_state["cur_df"]

    ref_neg = (ref_df["sentiment"] == "negative").mean()
    cur_neg = (cur_df["sentiment"] == "negative").mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Reference Articles", len(ref_df))
    col2.metric("Current Articles", len(cur_df))
    col3.metric(
        "Negative Sentiment",
        f"{cur_neg:.0%}",
        delta=f"{cur_neg - ref_neg:+.0%} vs baseline",
        delta_color="inverse",
    )
    col4.metric(
        "Avg Confidence",
        f"{cur_df['confidence'].mean():.1%}",
        delta=f"{cur_df['confidence'].mean() - ref_df['confidence'].mean():+.1%}",
    )

    with st.expander("Scored headlines", expanded=False):
        st.dataframe(cur_df, width="stretch", hide_index=True)

    st.subheader("Evidently Report")
    st.iframe(st.session_state["report_html"], height=900)
