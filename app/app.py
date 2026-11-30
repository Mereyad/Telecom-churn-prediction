"""Streamlit demo: churn risk, campaign channel and top reasons for one subscriber.

Run from the project root:  streamlit run app/app.py
Needs data/processed/feature_mart.parquet (notebooks 02-05) and models/churn_model.txt.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scoring import ChurnScorer  # noqa: E402

MART = ROOT / "data" / "processed" / "feature_mart.parquet"
ACTION_TEXT = {
    "call": "Call from the call center with the 1,000 KZT bonus",
    "sms": "SMS / push with the 1,000 KZT bonus",
    "none": "Leave alone this month",
}
BLUE, ORANGE = "#257de0", "#f47230"

st.set_page_config(page_title="Churn risk demo", layout="wide")


@st.cache_resource
def get_scorer():
    return ChurnScorer()


@st.cache_data
def load_subscribers():
    from src.modeling import split  # sklearn is only needed here
    mart = pd.read_parquet(MART)
    _, _, test = split(mart)
    scored = get_scorer().score(test)
    return test.set_index("customer_id"), scored.set_index(test["customer_id"])


def reasons_chart(reasons):
    r = pd.DataFrame(reasons).iloc[::-1]
    labels = [f"{l} = missing" if v is None or pd.isna(v) else (f"{l} = {v:,.2f}" if isinstance(v, float) else f"{l} = {v}")
              for l, v in zip(r["label"], r["value"])]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(labels, r["effect"], color=[ORANGE if e > 0 else BLUE for e in r["effect"]], height=0.6)
    ax.axvline(0, color="#666666", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Pushes risk down  <  0  >  pushes risk up")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


st.title("Churn risk for Operator X")
st.caption("Model trained on Cell2Cell, money in KZT for a 10 M subscriber base. "
           "Probabilities are adjusted to a real churn rate of 2.5% a month.")

if not MART.exists():
    st.error("data/processed/feature_mart.parquet not found. Run notebooks 02-05 first (see README).")
    st.stop()

scorer = get_scorer()
subs, scored = load_subscribers()
order = scored.sort_values("churn_probability", ascending=False).index

tab_one, tab_campaign, tab_whatif = st.tabs(["One subscriber", "This month's campaign", "What if"])

with tab_one:
    # start with the riskiest subscriber who actually uses the phone (zero-usage rows have few readable reasons)
    default = next(c for c in order if subs.loc[c, "MonthlyMinutes"] >= 100)
    customer = st.selectbox("Subscriber (test set, sorted by risk)", order, index=list(order).index(default),
                            format_func=lambda c: f"{c}  ({scored.loc[c, 'churn_probability']:.1%})")
    row = scored.loc[customer]
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn risk next month", f"{row['churn_probability']:.1%}")
    c2.metric("Action", row["action"].upper())
    c3.metric("Expected profit of the action", f"{row['expected_profit_kzt']:,.0f} KZT")
    st.write(ACTION_TEXT[row["action"]])
    st.caption(f"Rule: call above {scorer.thresholds['call']:.0%} risk, SMS from {scorer.thresholds['sms']:.0%}, "
               f"otherwise no contact.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Top reasons")
        st.pyplot(reasons_chart(row["reasons"]))
    with right:
        st.subheader("Key facts")
        s = subs.loc[customer]
        st.table(pd.DataFrame({"value": [
            f"{s['MonthsInService']:.0f}",
            f"{s['CurrentEquipmentDays']:.0f}",
            "n/a" if pd.isna(s["minutes_change_ratio"]) else f"{s['minutes_change_ratio']:+.0%}",
            "n/a" if pd.isna(s["MonthlyMinutes"]) else f"{s['MonthlyMinutes']:.0f}",
            "n/a" if pd.isna(s["drops_per_100_min"]) else f"{s['drops_per_100_min']:.1f}",
            "yes" if s["churn"] == 1 else "no",
        ]}, index=["Months with the operator", "Handset age, days", "Change in minutes",
                   "Minutes per month", "Dropped calls per 100 min", "Actually churned (test label)"]))

with tab_campaign:
    scale = 10_000_000 / len(scored)
    plan = (scored.groupby("action")
            .agg(subscribers=("churn_probability", "size"), avg_risk=("churn_probability", "mean"),
                 profit=("expected_profit_kzt", "sum"))
            .reindex(["call", "sms", "none"]))
    plan["subscribers"] = (plan["subscribers"] * scale).round(-2)
    plan["profit"] = plan["profit"] * scale
    st.subheader("Campaign plan for a 10 M base")
    st.dataframe(plan.style.format({"subscribers": "{:,.0f}", "avg_risk": "{:.1%}", "profit": "{:,.0f} KZT"}))
    st.metric("Expected profit per month", f"{plan['profit'].sum() / 1e6:,.1f} M KZT")
    st.caption("Before a full rollout this plan should go through the pilot from notebook 09 "
               "(2 months, 20% control group).")

with tab_whatif:
    st.write("Change a few values for the selected subscriber and see how the risk moves.")
    base = subs.loc[[customer], scorer.features].copy()
    col1, col2, col3 = st.columns(3)
    t0 = int(base["MonthsInService"].iloc[0])
    h0 = int(round(base["CurrentEquipmentDays"].fillna(0).iloc[0], -1))
    m_raw = base["minutes_change_ratio"].iloc[0]
    m0 = 0.0 if pd.isna(m_raw) else round(float(min(max(m_raw, -1.0), 1.5)) * 20) / 20
    tenure = col1.slider("Months with the operator", 6, 61, t0)
    handset = col2.slider("Handset age, days", 0, 1800, h0, step=10)
    change = col3.slider("Change in minutes", -1.0, 1.5, m0, step=0.05)
    changed = base.copy()
    # only overwrite what the user actually moved, so untouched values stay exactly as in the data
    if tenure != t0:
        changed["MonthsInService"] = tenure
        changed["tenure_near_one_year"] = int(10 <= tenure <= 13)
    if handset != h0:
        changed["CurrentEquipmentDays"] = handset
        changed["handset_near_one_year"] = int(300 <= handset <= 390)
    if change != m0:
        changed["minutes_change_ratio"] = change
    new = scorer.score(changed).iloc[0]
    old = scored.loc[customer]
    a, b = st.columns(2)
    a.metric("Risk now", f"{old['churn_probability']:.1%}")
    b.metric("Risk with these values", f"{new['churn_probability']:.1%}",
             delta=f"{(new['churn_probability'] - old['churn_probability']) * 100:+.1f} pp", delta_color="inverse")
    st.write(f"Action: {new['action'].upper()}. {ACTION_TEXT[new['action']]}")
