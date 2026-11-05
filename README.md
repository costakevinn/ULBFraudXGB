# 🚀 ULBFraudXGB — Credit Card Fraud Detection with XGBoost, SQL and Python

ULBFraudXGB is an end-to-end fraud detection project: a SQL data pipeline (DuckDB), exploratory analysis (pandas), an XGBoost model and a decision threshold chosen by business cost, delivered as an installable Python package with a command-line tool.

It is built for a highly imbalanced problem (0.17% of transactions are fraud), where accuracy is meaningless and a careless split gives misleading results.

**Author:** Kevin Mota da Costa

**Portfolio:** [https://costakevinn.github.io](https://costakevinn.github.io)

**LinkedIn:** [https://linkedin.com/in/costakevinnn](https://linkedin.com/in/costakevinnn)

---

![Precision-recall curve](reports/figures/precision_recall.png)

---

## 📊 Results

Evaluated once on a later, held-out time period (42,561 transactions, 52 frauds):

* **3 out of 4 frauds caught**, and **3 out of 4 alerts are real fraud** (precision 0.75, recall 0.75)
* **57% lower total cost** than having no model
* **Average precision 0.75** versus 0.61 for a single-feature baseline

| | Flagged | Not flagged |
|---|---|---|
| **Fraud** | 39 | 13 |
| **Legitimate** | 13 | 42,496 |

| Cost by threshold | Feature importance |
|---|---|
| ![Cost](reports/figures/cost_by_threshold.png) | ![Importance](reports/figures/feature_importance.png) |

The numbers come from the held-out test period; validation scores were higher because the threshold and the number of trees were tuned there.

---

## 💡 What This Project Demonstrates

* **Data engineering:** layered SQL pipeline in DuckDB (staging, core, validation) with typed tables, constraints and reconciliation checks
* **Exploratory data analysis:** class imbalance, amount and time behavior, documented decisions
* **Machine learning:** XGBoost with class weighting and early stopping
* **Imbalanced classification:** average precision as the main metric, tested against a baseline
* **Data leakage prevention:** time-based train/validation/test split
* **Cost-sensitive decisions:** the threshold minimizes total cost, not an arbitrary score
* **Software engineering:** installable Python package, command-line tool, Makefile, Docker

---

## 🧠 How It Works

CSV download
→ DuckDB: raw copy, clean typed table, validation checks
→ Time-based split (70% train / 15% validation / 15% test)
→ XGBoost with class weighting
→ Threshold chosen by cost on validation
→ One-time evaluation on test
→ Saved model, metrics and figures

---

## 📐 Modeling Choices

| Choice | Why |
|---|---|
| **Time-based split** | Train on the past, test on the future, as in production; a random split leaks the future into training |
| **Class weighting** (≈ 542, the ratio of legitimate to fraud) | Fraud is 0.17% of the data; without weighting the model can ignore it |
| **Average precision as the main metric** | Accuracy is meaningless at this imbalance, and ROC AUC looks high for any reasonable scorer |
| **Single-feature baseline** (`-V14`) | A strong simple rule the model has to clearly beat |
| **Threshold chosen by cost** | A missed fraud costs more than a false alarm, so the threshold minimizes total cost instead of using 0.5 |

```
cost(τ) = Σ amount(missed frauds) + c · number of flagged transactions,        c = review cost (assumed 5)
```

---

## 🗂 Data and Structure

[ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 European card transactions, 492 frauds. Features are `V1`–`V28` (anonymised) and `Amount`.

```
ULBFraudXGB/
├── etl/               # Download script
├── sql/               # Database layers: stg, core, validation
├── notebooks/         # Exploration behind each decision
├── src/ulbfraudxgb/   # Training, evaluation, prediction, CLI
├── models/            # Trained model
├── reports/           # Metrics and figures
├── examples/          # Sample input and example script
└── docs/              # Technical documentation (PDF)
```

Known limitations: the test set holds only 52 frauds, so the metrics are noisy; the review cost is an assumption; the features are anonymised, so the model only scores data in the same format.

---

## 🛠 Tech Stack

### Programming

* Python
* SQL

### Machine Learning

* XGBoost
* scikit-learn
* Fraud detection, imbalanced classification, cost-sensitive learning

### Data

* DuckDB
* pandas
* NumPy
* ETL, data validation

### Visualization

* Matplotlib

### Engineering

* Docker / Docker Compose
* Make
* Git / GitHub
* Linux

---

## ▶ Usage

### Score your own transactions

```bash
git clone <repo-url>
cd ULBFraudXGB
pip install -e .

ulbfraudxgb examples/sample_transactions.csv
```

This writes `sample_transactions_scored.csv` with two new columns: `fraud_proba` and `is_flagged`. The input needs the columns `V1`–`V28` and `Amount`. Use `-t 0.8` to change the decision threshold.

### Example

```bash
python examples/score_sample.py
```

The sample has 100 transactions from the test period: 10 frauds and 90 legitimate ones (a 10% fraud rate, far above the real 0.17%, so there is something to show). The model flags 9 of the 10 frauds and none of the legitimate ones.

The most suspicious transactions (`True label` is known only because this is test data):

| Time (s) | Amount | True label | Fraud probability | Decision |
|---|---|---|---|---|
| 152036 | 1.00 | fraud | 0.999 | flagged |
| 160537 | 4.69 | fraud | 0.999 | flagged |
| 160870 | 0.77 | fraud | 0.999 | flagged |
| 152098 | 1.00 | fraud | 0.998 | flagged |
| 153875 | 0.00 | fraud | 0.996 | flagged |
| 158638 | 296.00 | fraud | 0.996 | flagged |
| 157207 | 4.97 | fraud | 0.996 | flagged |
| 163181 | 39.98 | fraud | 0.992 | flagged |

![Example output](examples/sample_scores.png)

### Rebuild everything from scratch

Requires Docker and `make`.

```bash
make build                    # start the container (keep this terminal open)
make data db train evaluate   # in another terminal
```

---

## 📄 Documentation

Technical documentation (data pipeline, experimental design, model, threshold, results, software): [`docs/ULBFraudXGB_documentation.pdf`](docs/ULBFraudXGB_documentation.pdf)

---

## 🌐 Portfolio

This project is part of my Machine Learning portfolio:
👉 [https://costakevinn.github.io](https://costakevinn.github.io)

---

## License

MIT License — see `LICENSE` for details.