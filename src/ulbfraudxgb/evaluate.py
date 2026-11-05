"""Evaluate the saved model on the test set; write metrics and figures to reports/."""
import json

import matplotlib

matplotlib.use("Agg")  # no display inside the container
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from .data import ROOT, load_core, time_split
from .predict import load_model
from .train import REVIEW_COST, total_cost

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
THRESHOLDS = np.linspace(0.01, 0.99, 99)

# One color per entity: blue = the model, grey = reference, orange = chosen threshold.
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREY, LIGHT_GREY = "#2a78d6", "#eb6834", "#8a8985", "#b8b7b2"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "font.size": 10,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlecolor": INK, "axes.titlepad": 12,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "lines.linewidth": 2.2,
})


def pr_curve(y, scores, flagged, threshold):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for (name, s), color in zip(scores.items(), (BLUE, GREY)):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, label=name)
    ax.axhline(y.mean(), color=LIGHT_GREY, ls="--", lw=1, label="random")

    prec, rec = precision_score(y, flagged), recall_score(y, flagged)
    ax.scatter(rec, prec, s=70, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=3,
               label="chosen threshold")
    ax.annotate(f"threshold {threshold:.2f}\nprecision {prec:.2f}\nrecall {rec:.2f}",
                xy=(rec, prec), xytext=(0.80, 0.62), textcoords="data",
                ha="left", va="center", color=MUTED, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=LIGHT_GREY, lw=1, shrinkA=4, shrinkB=6))

    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall on the test set")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
    return fig


def cost_curves(scored, threshold):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    styles = {"validation": "--", "test": "-"}
    no_model = {}
    for name, (proba, y, amount) in scored.items():
        costs = [total_cost(proba, y, amount, t) for t in THRESHOLDS]
        ax.plot(THRESHOLDS, costs, color=BLUE, ls=styles[name], lw=2 if name == "test" else 1.6, label=name)
        no_model[name] = amount[y == 1].sum()

    ax.axvline(threshold, color=ORANGE, ls=":", lw=1.6, label="chosen threshold")
    test_cost = total_cost(*scored["test"], threshold)
    ax.scatter(threshold, test_cost, s=60, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.annotate(f"{test_cost:,.0f}", xy=(threshold, test_cost), xytext=(-8, 10),
                textcoords="offset points", ha="right", color=MUTED, fontsize=9)

    ax.axhline(no_model["test"], color=GREY, ls="--", lw=1)
    ax.text(0.01, no_model["test"], "no model (test)", transform=ax.get_yaxis_transform(),
            va="bottom", color=MUTED, fontsize=9)

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set(xlabel="threshold", ylabel="total cost", xlim=(0, 1),
           ylim=(0, 1.1 * max(no_model.values())), title="Total cost by threshold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
    return fig


def importance(model, n=10):
    scores = model.get_booster().get_score(importance_type="total_gain")
    top = sorted(scores.items(), key=lambda kv: kv[1])[-n:]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh([k.upper() for k, _ in top], [v / 1e6 for _, v in top], color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="total gain (millions)", title=f"Top {n} features by total gain")
    return fig


def main():
    parts = time_split(load_core())
    fm = load_model()

    scored = {}
    for name in ("validation", "test"):
        d = parts[name]
        scored[name] = (fm.predict_proba(d).to_numpy(), d["is_fraud"].to_numpy(), d["amount"].to_numpy())

    proba, y, amount = scored["test"]
    flagged = proba >= fm.threshold
    baseline = -parts["test"]["v14"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, flagged).ravel()

    metrics = {
        "threshold": fm.threshold,
        "review_cost": REVIEW_COST,
        "test": {
            "average_precision": {
                "xgboost": average_precision_score(y, proba),
                "baseline_v14": average_precision_score(y, baseline),
            },
            "roc_auc": {
                "xgboost": roc_auc_score(y, proba),
                "baseline_v14": roc_auc_score(y, baseline),
            },
            "precision": precision_score(y, flagged),
            "recall": recall_score(y, flagged),
            "cost_with_model": round(float(total_cost(proba, y, amount, fm.threshold)), 2),
            "cost_without_model": round(float(amount[y == 1].sum()), 2),
            "confusion": {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)},
        },
    }

    FIGURES.mkdir(parents=True, exist_ok=True)
    figures = {
        "precision_recall.png": pr_curve(y, {"xgboost": proba, "baseline: -v14": baseline}, flagged, fm.threshold),
        "cost_by_threshold.png": cost_curves(scored, fm.threshold),
        "feature_importance.png": importance(fm.model),
    }
    for name, fig in figures.items():
        fig.tight_layout()
        fig.savefig(FIGURES / name, dpi=200)
        plt.close(fig)

    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps(metrics["test"], indent=2, default=float))


if __name__ == "__main__":
    main()