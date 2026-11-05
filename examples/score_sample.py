"""Example: score a sample of transactions with the trained model and show the result."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ulbfraudxgb import load_model

here = Path(__file__).parent
model = load_model()
result = model.predict(pd.read_csv(here / "sample_transactions.csv"))
result["actual"] = result["Class"].map({0: "legit", 1: "fraud"})
result["decision"] = result["is_flagged"].map({True: "flagged", False: "not flagged"})

# Table: the most suspicious transactions, as Markdown ready for the docs
top = result.nlargest(8, "fraud_proba")
table = pd.DataFrame({
    "Time (s)": top["Time"].astype(int),
    "Amount": top["Amount"].map("{:,.2f}".format),
    "True label": top["actual"],
    "Fraud probability": top["fraud_proba"].map("{:.3f}".format),
    "Decision": top["decision"],
})
lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
lines += ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
markdown = "\n".join(lines)
(here / "sample_results.md").write_text(markdown + "\n")

print(f"{len(result)} transactions scored, {result['is_flagged'].sum()} flagged "
      f"at threshold {model.threshold:.2f}\n")
print(markdown)

# Figure: probabilities by true class (left) and the decisions (right)
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#e4e3df", "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
})
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [2.3, 1]})

jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(result))
ax.axvspan(model.threshold, 1, color=ORANGE, alpha=0.10, lw=0)
ax.scatter(result["fraud_proba"], result["Class"] + jitter, s=38, alpha=0.8,
           c=result["Class"].map({0: GREY, 1: BLUE}), edgecolor="#fcfcfb", linewidth=0.6)
ax.axvline(model.threshold, color=ORANGE, ls=":", lw=1.6, label=f"threshold {model.threshold:.2f} (flagged above)")
ax.legend(loc="center", frameon=False)
ax.set(xlabel="fraud probability", xlim=(-0.02, 1.02), ylim=(-0.6, 1.6), yticks=[0, 1],
       yticklabels=["legit", "fraud"], title="Fraud probability by true class")
ax.grid(axis="x", color="#e4e3df", lw=0.6)
ax.set_axisbelow(True)

counts = pd.crosstab(result["actual"], result["decision"]).reindex(
    index=["fraud", "legit"], columns=["flagged", "not flagged"], fill_value=0)
for i, row in enumerate(counts.index):
    for j, col in enumerate(counts.columns):
        correct = (row == "fraud") == (col == "flagged")
        ax2.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor="#dce9fa" if correct else "#fbe0d5",
                                    edgecolor="#fcfcfb", linewidth=3))
        ax2.text(j + 0.5, 1.5 - i, counts.loc[row, col], ha="center", va="center",
                 fontsize=17, fontweight="bold")
ax2.set(xlim=(0, 2), ylim=(0, 2), xticks=[0.5, 1.5], xticklabels=counts.columns,
        yticks=[0.5, 1.5], yticklabels=["legit", "fraud"], title="Decisions")
for side in ax2.spines.values():
    side.set_visible(False)

fig.tight_layout()
fig.savefig(here / "sample_scores.png", dpi=200)
print(f"\nFigure saved to {here / 'sample_scores.png'}")