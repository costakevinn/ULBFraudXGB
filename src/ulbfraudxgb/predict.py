"""Load the saved model and score transactions."""
import json

import pandas as pd
import xgboost as xgb

from .data import MODELS


class FraudModel:
    def __init__(self, model: xgb.XGBClassifier, threshold: float, features: list[str]):
        self.model = model
        self.threshold = threshold
        self.features = features

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        """Probability of fraud for each row. Accepts V1..V28 / Amount in any case."""
        X = df.rename(columns=str.lower)
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        return pd.Series(self.model.predict_proba(X[self.features])[:, 1], index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """The input plus fraud_proba and is_flagged (probability >= threshold)."""
        proba = self.predict_proba(df)
        return df.assign(fraud_proba=proba, is_flagged=proba >= self.threshold)


def load_model(path=MODELS) -> FraudModel:
    config = json.loads((path / "config.json").read_text())
    model = xgb.XGBClassifier()
    model.load_model(path / "xgb_fraud.json")
    return FraudModel(model, config["threshold"], config["features"])