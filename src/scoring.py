"""Scoring for the demo app and the API (stage 10).

Uses the LightGBM model saved as a plain text file (models/churn_model.txt), which loads the
same way on any machine with LightGBM installed, unlike a pickle.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import economics as E
from src.synthetic import load_economics

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "churn_model.txt"
META_FILE = MODEL_DIR / "model_meta.json"

# plain-language names for the reasons shown to a CRM agent
LABELS = {
    "CurrentEquipmentDays": "Handset age (days)",
    "MonthsInService": "Months with the operator",
    "tenure_near_one_year": "Around 1 year with the operator",
    "handset_near_one_year": "Handset around 1 year old",
    "minutes_change_ratio": "Change in minutes",
    "PercChangeMinutes": "Change in minutes (absolute)",
    "revenue_change_ratio": "Change in revenue",
    "syn_minutes_last_vs_base": "Last month minutes vs usual",
    "syn_minutes_cv": "Month-to-month swings in minutes",
    "syn_data_last_vs_base": "Last month data vs usual",
    "MonthlyMinutes": "Minutes per month",
    "MonthlyRevenue": "Monthly bill",
    "TotalRecurringCharge": "Monthly plan fee",
    "recurring_share": "Plan fee share of the bill",
    "OverageMinutes": "Minutes over the plan",
    "drops_per_100_min": "Dropped calls per 100 minutes",
    "DroppedCalls": "Dropped calls",
    "CustomerCareCalls": "Calls to customer care",
    "MadeCallToRetentionTeam": "Called the retention team",
    "CreditRating": "Credit rating (1 = best)",
    "region": "Region",
    "AgeHH1": "Age",
    "UniqueSubs": "Lines on the account",
    "HandsetWebCapable": "Phone can use the internet",
    "HandsetRefurbished": "Refurbished phone",
    "HandsetPrice": "Handset price",
    "Handsets": "Phones used on the account",
    "revenue_per_minute": "Bill per minute",
}


def export_model(bundle: dict, sample_rate: float) -> None:
    """Save the trained model from notebook 06 as text + metadata."""
    MODEL_DIR.mkdir(exist_ok=True)
    bundle["model"].booster_.save_model(str(MODEL_FILE))
    categorical = [c for c in bundle["features"] if c in ("region", "cellphone_user", "marital_status", "prizm_code")]
    META_FILE.write_text(json.dumps({"features": bundle["features"], "categorical": categorical,
                                     "sample_churn_rate": sample_rate}, indent=2), encoding="utf-8")


class ChurnScorer:
    def __init__(self):
        self.booster = lgb.Booster(model_file=str(MODEL_FILE))
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
        self.features = meta["features"]
        self.categorical = meta["categorical"]
        self.sample_rate = meta["sample_churn_rate"]
        econ = load_economics()
        self.real_rate = econ["operator"]["monthly_churn_rate"]
        self.prm_sms = E.params_from_config(econ, "sms_push")
        self.prm_call = E.params_from_config(econ, "operator_call")
        self.thresholds = {"sms": E.break_even_probability(self.prm_sms),
                           "call": E.call_vs_sms_threshold(self.prm_sms, self.prm_call)}

    def prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Put columns in the model's order; missing columns become NaN."""
        X = rows.reindex(columns=self.features)
        for c in self.features:
            if c in self.categorical:
                X[c] = X[c].astype("category")
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def score(self, rows: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        X = self.prepare(rows)
        proba = self.booster.predict(X)
        q = E.prior_correction(proba, self.sample_rate, self.real_rate)
        plan = E.plan_campaign(q, self.prm_sms, self.prm_call)
        contrib = self.booster.predict(X, pred_contrib=True)[:, :-1]  # last column is the bias

        reasons = []
        for i in range(len(X)):
            idx = np.argsort(-np.abs(contrib[i]))[:top_n]
            reasons.append([{"feature": self.features[j],
                             "label": LABELS.get(self.features[j], self.features[j]),
                             "value": None if pd.isna(X.iloc[i, j]) else (X.iloc[i, j] if isinstance(X.iloc[i, j], str) else float(X.iloc[i, j])),
                             "effect": float(contrib[i, j])} for j in idx])
        return pd.DataFrame({"churn_probability": q, "sample_level_probability": proba,
                             "action": plan["action"].to_numpy(), "expected_profit_kzt": plan["profit"].to_numpy(),
                             "reasons": reasons},
                            index=rows.index)


if __name__ == "__main__":
    # after running notebook 06: python -m src.scoring
    import joblib

    bundle = joblib.load(MODEL_DIR / "churn_model.pkl")
    rate = pd.read_parquet(ROOT / "data" / "processed" / "feature_mart.parquet", columns=["churn"])["churn"].mean()
    export_model(bundle, rate)
    print(f"Saved {MODEL_FILE.relative_to(ROOT)} and {META_FILE.relative_to(ROOT)}")
