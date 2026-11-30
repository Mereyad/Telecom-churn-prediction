"""Pilot A/B test of the retention campaign (stage 9): simulation and analysis."""
import numpy as np
import pandas as pd
from scipy.stats import norm


def simulate_pilot(q, control_share: float, save_rate: float, loyal_take_rate: float,
                   rng: np.random.Generator) -> pd.DataFrame:
    """One simulated pilot. q = true churn probabilities of the targeted subscribers.

    Treatment: gets the offer. Control: gets nothing. Outcomes are churn within 60 days
    and whether the bonus was redeemed.
    """
    q = np.asarray(q, dtype=float)
    n = len(q)
    treated = rng.random(n) >= control_share
    would_churn = rng.random(n) < q
    saved = treated & would_churn & (rng.random(n) < save_rate)
    churned = would_churn & ~saved
    loyal_takes = treated & ~would_churn & (rng.random(n) < loyal_take_rate)
    bonus = saved | loyal_takes
    return pd.DataFrame({"group": np.where(treated, "treatment", "control"),
                         "churned": churned.astype(int), "bonus_redeemed": bonus.astype(int)})


def analyze(df: pd.DataFrame, value: float, bonus: float, contact_cost: float, alpha: float = 0.05) -> dict:
    """Estimate save rate and profit per contacted subscriber with confidence intervals.

    profit per contacted = (churn_control - churn_treatment) * V - bonus * redemption_rate - contact_cost
    """
    t = df[df["group"] == "treatment"]
    c = df[df["group"] == "control"]
    p_t, p_c = t["churned"].mean(), c["churned"].mean()
    r_t = t["bonus_redeemed"].mean()
    n_t, n_c = len(t), len(c)

    diff = p_c - p_t
    se_diff = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    z = norm.ppf(1 - alpha / 2)
    p_value = 2 * (1 - norm.cdf(abs(diff) / se_diff)) if se_diff > 0 else np.nan

    profit = diff * value - bonus * r_t - contact_cost
    se_profit = np.sqrt((value * se_diff) ** 2 + (bonus ** 2) * r_t * (1 - r_t) / n_t)
    z_one_sided = norm.ppf(1 - alpha)

    return {
        "n_treatment": n_t, "n_control": n_c,
        "churn_control": p_c, "churn_treatment": p_t,
        "churn_reduction": diff, "reduction_ci_low": diff - z * se_diff, "reduction_ci_high": diff + z * se_diff,
        "p_value": p_value,
        "save_rate": diff / p_c if p_c > 0 else np.nan,
        "redemption_rate": r_t,
        "profit_per_contact": profit,
        "profit_ci_low": profit - z * se_profit, "profit_ci_high": profit + z * se_profit,
        "launch": profit - z_one_sided * se_profit > 0,
    }
