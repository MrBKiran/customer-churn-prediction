import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churn import explain, sample, train  # noqa: E402
from churn.predict import score  # noqa: E402
from churn.schema import CATEGORICAL, FEATURES, clean  # noqa: E402

st.set_page_config(page_title="Churn risk (historical sample)", layout="wide")
st.title("Which accounts resemble churned customers?")
st.caption("Snapshot classification on a historical sample. No forecast horizon, no causal claims.")


@st.cache_resource
def load():
    path = ROOT / "artifacts" / "model.joblib"
    if path.exists():
        return joblib.load(path), False  # only ever load the file this repo trained
    return train.run(sample.make(1500))[0], True


bundle, synthetic = load()
if synthetic:
    st.warning("No trained model found: using a demo model fitted on synthetic data. Run the training command.")
single, batch = st.tabs(["One account", "Batch report"])

with single:
    with st.form("account"):
        cols = st.columns(3)
        row = {c: cols[i % 3].selectbox(c, bundle["categories"][c]) for i, c in enumerate(CATEGORICAL)}
        row["SeniorCitizen"] = int(cols[0].checkbox("Senior citizen"))
        row["tenure"] = cols[1].number_input("Tenure (months)", 0, 120, 12)
        row["MonthlyCharges"] = cols[2].number_input("Monthly charges", 0.0, 500.0, 70.0)
        row["TotalCharges"] = cols[0].number_input("Total charges", 0.0, 50000.0, 840.0)
        ok = st.form_submit_button("Score")
    if ok:
        one = pd.DataFrame([row])
        out, _ = score(bundle, one)
        r = out.iloc[0]
        st.metric("Risk score", f"{r.risk:.0%}", "review: near cutoff" if r.review else None, delta_color="off")
        st.write(f"Contact-list cutoff (top 10% on validation): {bundle['cutoff']:.0%}")
        st.subheader("Signals for this account compared with the typical account")
        st.dataframe(pd.DataFrame(explain.local(bundle["model"], clean(one)[0][FEATURES], bundle["typical"])).astype(str))

with batch:
    up = st.file_uploader("CSV with the training columns", type="csv")
    df = pd.read_csv(up) if up else sample.make(200, seed=7)
    if not up:
        st.info("Showing fictitious accounts.")
    try:
        out, rejected = score(bundle, df)
    except ValueError as e:
        st.error(str(e))
    else:
        st.write(f"{len(out)} scored, {len(rejected)} rejected, {int(out.review.sum()) if len(out) else 0} to review.")
        if len(out):
            st.bar_chart(pd.cut(out.risk, [i / 10 for i in range(11)], include_lowest=True).astype(str).value_counts().sort_index())
            st.dataframe(out.sort_values("risk", ascending=False))
            st.download_button("Export (row numbers only)", out.to_csv(index=False), "churn_scores.csv")
        if rejected:
            st.dataframe(pd.DataFrame(rejected))
