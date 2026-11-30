"""Builds the feature mart (stage 5) by running the SQL files in sql/ with DuckDB."""
import duckdb
import pandas as pd

from src.data import PROCESSED_DIR, ROOT, load_clean

SQL_DIR = ROOT / "sql"
SYNTHETIC_DIR = ROOT / "data" / "synthetic"
MART_FILE = PROCESSED_DIR / "feature_mart.parquet"

TARGET = "churn"
ID_COL = "customer_id"
CATEGORICAL = ["region", "cellphone_user", "marital_status", "prizm_code"]


def read_sql(name: str) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8")


def connect() -> duckdb.DuckDBPyConnection:
    """DuckDB connection with the clean table and the synthetic logs as views."""
    con = duckdb.connect()
    con.register("subs", load_clean())
    con.execute(f"CREATE VIEW usage_monthly AS SELECT * FROM '{(SYNTHETIC_DIR / 'usage_monthly.parquet').as_posix()}'")
    con.execute(f"CREATE VIEW billing_monthly AS SELECT * FROM '{(SYNTHETIC_DIR / 'billing_monthly.parquet').as_posix()}'")
    return con


def build_feature_mart(con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    con = con or connect()
    con.execute("CREATE OR REPLACE VIEW subscriber_features AS " + read_sql("01_subscriber_features.sql"))
    con.execute("CREATE OR REPLACE VIEW usage_features AS " + read_sql("02_usage_features.sql"))
    con.execute("CREATE OR REPLACE VIEW billing_features AS " + read_sql("03_billing_features.sql"))
    mart = con.sql(read_sql("04_feature_mart.sql")).df()
    for col in CATEGORICAL:
        mart[col] = mart[col].astype("category")
    return mart


def save_feature_mart(mart: pd.DataFrame) -> None:
    mart.to_parquet(MART_FILE, index=False)


def load_feature_mart() -> pd.DataFrame:
    return pd.read_parquet(MART_FILE)
