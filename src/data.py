"""Loading and basic cleaning of the Cell2Cell dataset.

Cleaning for stage 2. Why each rule is there is explained in
notebooks/02_data_overview.ipynb.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

TRAIN_FILE = "cell2celltrain.csv"
CLEAN_FILE = "cell2cell_clean.parquet"

# Usage and billing fields that are missing together for the same 156 subscribers.
USAGE_COLS = [
    "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
    "DirectorAssistedCalls", "OverageMinutes", "RoamingCalls",
]

# Values that physically cannot be negative (billing adjustments, data errors).
NON_NEGATIVE_COLS = ["MonthlyRevenue", "TotalRecurringCharge", "CurrentEquipmentDays"]

# In these columns 0 means "unknown", not a real value.
ZERO_MEANS_UNKNOWN = ["AgeHH1", "AgeHH2", "IncomeGroup"]

YES_NO_COLS = [
    "ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "TruckOwner",
    "RVOwner", "BuysViaMailOrder", "RespondsToMailOffers", "OptOutMailings",
    "NonUSTravel", "OwnsComputer", "HasCreditCard", "OwnsMotorcycle",
    "MadeCallToRetentionTeam",
]


def load_raw(file_name: str = TRAIN_FILE) -> pd.DataFrame:
    """Read a raw Cell2Cell CSV from data/raw/."""
    path = RAW_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download steps.")
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the stage 2 cleaning rules and return a new DataFrame."""
    df = df.copy()

    # Target: Yes/No -> 1/0.
    df["Churn"] = (df["Churn"] == "Yes").astype("int8")

    # Flag the subscribers with no usage and billing data before anything else.
    df["UsageMissing"] = df["MonthlyRevenue"].isna().astype("int8")

    for col in NON_NEGATIVE_COLS:
        df[col] = df[col].clip(lower=0)

    for col in ZERO_MEANS_UNKNOWN:
        df[col] = df[col].replace(0, np.nan)

    # HandsetPrice is numeric with the text value "Unknown".
    df["HandsetPrice"] = pd.to_numeric(df["HandsetPrice"], errors="coerce")

    # "1-Highest" ... "7-Lowest" -> 1 ... 7 (higher number = worse credit).
    df["CreditRating"] = df["CreditRating"].str[0].astype("int8")

    for col in YES_NO_COLS:
        df[col] = (df[col] == "Yes").astype("int8")

    # Two contradictory flags become one feature: New / NotNew / Unknown.
    df["CellphoneUser"] = np.select(
        [df["NewCellphoneUser"] == "Yes", df["NotNewCellphoneUser"] == "Yes"],
        ["New", "NotNew"],
        default="Unknown",
    )
    df = df.drop(columns=["NewCellphoneUser", "NotNewCellphoneUser"])

    # Homeownership has only "Known" and "Unknown".
    df["HomeownershipKnown"] = (df["Homeownership"] == "Known").astype("int8")
    df = df.drop(columns=["Homeownership"])

    for col in ["ServiceArea", "PrizmCode", "Occupation", "MaritalStatus", "CellphoneUser"]:
        df[col] = df[col].astype("category")

    return df


def save_clean(df: pd.DataFrame, file_name: str = CLEAN_FILE) -> Path:
    """Save the cleaned table to data/processed/ as Parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / file_name
    df.to_parquet(path, index=False)
    return path


def load_clean(file_name: str = CLEAN_FILE) -> pd.DataFrame:
    """Read the cleaned table produced by notebooks/02_data_overview.ipynb."""
    return pd.read_parquet(PROCESSED_DIR / file_name)
