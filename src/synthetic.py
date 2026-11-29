"""Synthetic monthly logs built from the Cell2Cell snapshot (stage 3).

Cell2Cell has one row per subscriber. Here I spread each subscriber's numbers
over 6 months so there is something month-by-month to work with in SQL.

Rules I stick to:
- the generator never sees the Churn column (it's dropped at the start);
- every subscriber gets their own random noise, with a fixed seed;
- month 6 is the most recent month, right before the snapshot.

Subscribers without usage data (UsageMissing = 1) get no rows, same as in the
original data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data import ROOT

SYNTHETIC_DIR = ROOT / "data" / "synthetic"
N_MONTHS = 6
SEED = 42


def load_economics() -> dict:
    with open(ROOT / "config" / "economics.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _trend_path(level: np.ndarray, change_ratio: np.ndarray) -> np.ndarray:
    """Monthly path whose 6-month average equals `level`.

    Months 1-4 are flat, month 5 moves halfway, month 6 reaches (1 + change_ratio)
    times the flat part. Returns an array of shape (n_subscribers, 6).
    """
    shape = np.array([1, 1, 1, 1, 0.5, 1.0])
    steps = np.where(np.arange(N_MONTHS) < 4, 0.0, shape)
    mult = 1 + change_ratio[:, None] * steps[None, :]
    mult = mult / mult.mean(axis=1, keepdims=True)
    return level[:, None] * mult


def _ratio(change: pd.Series, level: pd.Series, low: float, high: float) -> np.ndarray:
    # In Cell2Cell the "PercChange" columns are absolute changes, not percents,
    # so I turn them into a ratio of the monthly level myself.
    r = change / level.where(level > 0)
    return r.fillna(0).clip(low, high).to_numpy()


def generate(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (usage, billing) monthly tables."""
    df = df.drop(columns=["Churn"], errors="ignore")
    df = df[df["UsageMissing"] == 0].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n = len(df)

    econ = load_economics()
    usd_to_kzt = econ["operator"]["arpu_month"] / df["MonthlyRevenue"].mean()

    ids = np.repeat(df["CustomerID"].to_numpy(), N_MONTHS)
    months = np.tile(np.arange(1, N_MONTHS + 1), n)

    # Voice minutes and calls follow the real minutes trend.
    r_min = _ratio(df["PercChangeMinutes"], df["MonthlyMinutes"], -0.95, 2.0)
    minutes = _trend_path(df["MonthlyMinutes"].to_numpy(), r_min)
    minutes = minutes * rng.lognormal(0, 0.15, size=minutes.shape)

    calls_out = rng.poisson(_trend_path(df["OutboundCalls"].to_numpy(), r_min))
    calls_in = rng.poisson(_trend_path(df["ReceivedCalls"].to_numpy(), r_min))

    # No trend for network problems and care calls, just monthly noise.
    dropped = rng.poisson(np.repeat(df["DroppedCalls"].to_numpy()[:, None], N_MONTHS, axis=1))
    care = rng.poisson(np.repeat(df["CustomerCareCalls"].to_numpy()[:, None], N_MONTHS, axis=1))

    # Mobile data doesn't exist in Cell2Cell (early 2000s). My assumption:
    # ~10 GB/month for a web-capable phone, ~2 GB otherwise, less for older
    # phones and older people, and it moves with the minutes trend at half strength.
    base_mb = np.where(df["HandsetWebCapable"] == 1, 10_000, 2_000).astype(float)
    base_mb *= np.exp(-df["CurrentEquipmentDays"].fillna(365).to_numpy() / 1500)
    age = df["AgeHH1"].fillna(40).to_numpy()
    base_mb *= np.clip((70 - age) / 30, 0.4, 1.5)
    base_mb *= rng.lognormal(0, 0.7, size=n)
    data_mb = _trend_path(base_mb, r_min / 2) * rng.lognormal(0, 0.2, size=(n, N_MONTHS))

    usage = pd.DataFrame({
        "customer_id": ids,
        "month": months,
        "voice_minutes": np.round(minutes.ravel(), 1),
        "calls_out": calls_out.ravel(),
        "calls_in": calls_in.ravel(),
        "dropped_calls": dropped.ravel(),
        "care_calls": care.ravel(),
        "data_mb": np.round(data_mb.ravel()).astype(int),
    })

    # Monthly charge in KZT follows the real revenue trend, scaled so that the
    # average charge equals Operator X's ARPU.
    r_rev = _ratio(df["PercChangeRevenues"], df["MonthlyRevenue"], -0.9, 2.0)
    charge = _trend_path(df["MonthlyRevenue"].to_numpy() * usd_to_kzt, r_rev)
    charge = np.round(charge * rng.lognormal(0, 0.05, size=charge.shape))

    # Late payments depend on credit rating (1 = best, 7 = worst) and on past
    # credit adjustments, not on churn.
    p_late = 0.04 + 0.04 * (df["CreditRating"].to_numpy() - 1)
    p_late = p_late + 0.05 * (df["AdjustmentsToCreditRating"].to_numpy() > 0)
    late = rng.random((n, N_MONTHS)) < p_late[:, None]
    days_late = np.where(late, 1 + rng.geometric(0.2, size=(n, N_MONTHS)), 0)

    partial = late & (rng.random((n, N_MONTHS)) < 0.15)
    paid = np.where(partial, np.round(charge * rng.uniform(0, 0.8, size=charge.shape)), charge)

    billing = pd.DataFrame({
        "customer_id": ids,
        "month": months,
        "charge_kzt": charge.ravel().astype(int),
        "paid_kzt": paid.ravel().astype(int),
        "days_late": days_late.ravel(),
    })
    return usage, billing


def save(usage: pd.DataFrame, billing: pd.DataFrame) -> list[Path]:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    paths = [SYNTHETIC_DIR / "usage_monthly.parquet", SYNTHETIC_DIR / "billing_monthly.parquet"]
    usage.to_parquet(paths[0], index=False)
    billing.to_parquet(paths[1], index=False)
    return paths
