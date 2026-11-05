"""Train the XGBoost model, choose the threshold by cost and save both."""
import json

import numpy as np
import xgboost as xgb

from .data import FEATURES, MODELS, load_core, time_split

REVIEW_COST = 5.0  # assumed cost of reviewing one flagged transaction


def fit(train, validation):
    """XGBoost with class weighting; stops when validation average precision stops improving."""
    spw = (train["is_fraud"] == 0).sum() / (train["is_fraud"] == 1).sum()
    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=4,
        scale_pos_weight=spw, eval_metric="aucpr",
        early_stopping_rounds=50, random_state=0,
    )
    model.fit(train[FEATURES], train["is_fraud"],
              eval_set=[(validation[FEATURES], validation["is_fraud"])], verbose=False)
    return model


def total_cost(proba, is_fraud, amount, threshold, review_cost=REVIEW_COST):
    """A missed fraud costs its amount; each flagged transaction costs a review."""
    flagged = proba >= threshold
    missed = amount[~flagged & (is_fraud == 1)].sum()
    return missed + review_cost * flagged.sum()


def choose_threshold(model, validation, review_cost=REVIEW_COST):
    """The threshold with the lowest total cost on validation."""
    proba = model.predict_proba(validation[FEATURES])[:, 1]
    is_fraud = validation["is_fraud"].to_numpy()
    amount = validation["amount"].to_numpy()
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [total_cost(proba, is_fraud, amount, t, review_cost) for t in thresholds]
    return float(thresholds[int(np.argmin(costs))])


def main():
    parts = time_split(load_core())
    model = fit(parts["train"], parts["validation"])
    threshold = choose_threshold(model, parts["validation"])

    MODELS.mkdir(exist_ok=True)
    model.save_model(MODELS / "xgb_fraud.json")
    (MODELS / "config.json").write_text(
        json.dumps({"threshold": threshold, "features": FEATURES}, indent=2)
    )
    print(f"trees: {model.best_iteration + 1}, threshold: {threshold:.2f}")


if __name__ == "__main__":
    main()