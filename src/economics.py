"""Retention campaign economics (stage 8). Formulas are explained in docs/01_business_problem.md."""
import numpy as np
import pandas as pd

from src.synthetic import load_economics


def params_from_config(econ: dict | None = None, channel: str = "sms_push") -> dict:
    econ = econ or load_economics()
    op, val, camp = econ["operator"], econ["subscriber_value"], econ["campaign"]
    return {
        "arpu": op["arpu_month"],
        "margin": val["margin"],
        "horizon": val["horizon_months"],
        "churn_rate": op["monthly_churn_rate"],
        "contact_cost": camp["contact_cost"][channel],
        "bonus": camp["bonus_cost"],
        "save_rate": camp["save_rate_call"] if channel == "operator_call" else camp["save_rate"],
        "loyal_take_rate": camp["loyal_take_rate"],
        "subscribers": op["subscribers"],
    }


def prior_correction(p, sample_rate: float, real_rate: float):
    """Move probabilities from the sample churn rate to the real one (Bayes rule on the odds)."""
    p = np.asarray(p, dtype=float)
    r1, r0 = real_rate / sample_rate, (1 - real_rate) / (1 - sample_rate)
    return p * r1 / (p * r1 + (1 - p) * r0)


def subscriber_value(prm: dict) -> float:
    return prm["arpu"] * prm["margin"] * prm["horizon"]


def expected_profit(q, prm: dict):
    """Expected profit in KZT from contacting each subscriber with churn probability q."""
    q = np.asarray(q, dtype=float)
    V, B = subscriber_value(prm), prm["bonus"]
    return q * prm["save_rate"] * (V - B) - (1 - q) * prm["loyal_take_rate"] * B - prm["contact_cost"]


def break_even_probability(prm: dict) -> float:
    V, B = subscriber_value(prm), prm["bonus"]
    a, s, C = prm["loyal_take_rate"], prm["save_rate"], prm["contact_cost"]
    return (a * B + C) / (s * (V - B) + a * B)


def profit_curve(q, prm: dict, scale: float) -> pd.DataFrame:
    """Cumulative expected profit when contacting the top-k subscribers by risk, scaled to the full base."""
    q = np.sort(np.asarray(q, dtype=float))[::-1]
    profit = np.cumsum(expected_profit(q, prm)) * scale
    k = np.arange(1, len(q) + 1)
    return pd.DataFrame({"share": k / len(q), "contacted": k * scale, "profit_kzt": profit, "threshold": q})


def best_campaign(q, prm: dict, scale: float) -> dict:
    curve = profit_curve(q, prm, scale)
    best = curve.loc[curve["profit_kzt"].idxmax()]
    if best["profit_kzt"] <= 0:
        return {"share": 0.0, "contacted": 0, "profit_kzt": 0.0, "threshold": np.nan}
    return best.to_dict()



def plan_campaign(q, prm_sms: dict, prm_call: dict) -> pd.DataFrame:
    """For each subscriber pick the most profitable action: call, SMS, or nothing."""
    q = np.asarray(q, dtype=float)
    p_sms, p_call = expected_profit(q, prm_sms), expected_profit(q, prm_call)
    action = np.select([(p_call > p_sms) & (p_call > 0), p_sms > 0], ["call", "sms"], "none")
    profit = np.where(action == "call", p_call, np.where(action == "sms", p_sms, 0.0))
    return pd.DataFrame({"q": q, "action": action, "profit": profit})


def call_vs_sms_threshold(prm_sms: dict, prm_call: dict) -> float:
    """Churn probability above which a call earns more than an SMS."""
    V, B = subscriber_value(prm_sms), prm_sms["bonus"]
    extra_cost = prm_call["contact_cost"] - prm_sms["contact_cost"]
    return extra_cost / ((prm_call["save_rate"] - prm_sms["save_rate"]) * (V - B))
