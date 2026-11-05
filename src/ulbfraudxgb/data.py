"""Read the core table and split it by time."""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "db" / "ulb_fraud.duckdb"
MODELS = ROOT / "models"

FEATURES = [f"v{i}" for i in range(1, 29)] + ["amount"]


def load_core(db: Path = DB) -> pd.DataFrame:
    """All transactions from core.transactions, in time order."""
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.sql("SELECT * FROM core.transactions ORDER BY transaction_id").df()
    finally:
        con.close()


def time_split(df: pd.DataFrame, train_end: float = 0.70, val_end: float = 0.85) -> dict[str, pd.DataFrame]:
    """The past trains, the future tests: cut by quantiles of time_s."""
    cut_train = df["time_s"].quantile(train_end)
    cut_val = df["time_s"].quantile(val_end)
    return {
        "train": df[df["time_s"] < cut_train],
        "validation": df[(df["time_s"] >= cut_train) & (df["time_s"] < cut_val)],
        "test": df[df["time_s"] >= cut_val],
    }