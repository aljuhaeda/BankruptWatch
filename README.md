# BankruptWatch — Corporate Bankruptcy Prediction

Ensemble machine learning models predicting corporate bankruptcy on the Taiwan Economic Journal (TEJ) financial dataset, comparing Random Forest against AdaBoost with SMOTE applied correctly (training fold only, after the train/test split) to avoid leaking synthetic minority-class data into evaluation.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![App screenshot](docs/app-screenshot.png)

## Overview

**Problem.** Predicting corporate bankruptcy from financial ratios is a heavily imbalanced classification task — only ~3% of companies in the dataset are bankrupt. A model that never predicts bankruptcy still scores ~97% accuracy while catching zero real cases, which makes accuracy alone a misleading headline number here.

**Approach.**

1. Cleaned and profiled the TEJ dataset (6,819 Taiwan-listed companies, 1999–2009, 95 financial ratios).
2. Split into train/test **before** any resampling or scaling, so the test set stays an untouched sample of the real ~97/3 class distribution.
3. Applied **SMOTE** to the training fold only, then trained and grid-search-tuned two ensemble classifiers: **Random Forest** and **AdaBoost**.
4. Evaluated with precision/recall/F1 on the bankrupt class and a confusion matrix — not just accuracy — since accuracy alone can't tell you whether the model actually catches bankruptcies.
5. Ranked driving financial ratios via Random Forest feature importance.

**Result.** Random Forest catches **57% of actual bankruptcies** (vs. 0% for a naive majority-class baseline), trading a few points of raw accuracy for a model that's actually useful as a screener. See **Results** below.

## Demo

**Live**: [bankruptwtch.streamlit.app](https://bankruptwtch.streamlit.app/) — adjust the 10 most influential financial ratios (sliders, defaulting to the training set's median), the rest default to their median, and it returns a predicted probability. With 85 ratios held at median, no slider setting reaches the flag threshold (the highest possible is 42%), so the demo shows how the probability moves rather than reproducing the recall figures below, which use all 95 ratios.

The app also has a **Real companies** picker: nine test-set rows with all 95 ratios, the model's probability and flag, and what really happened. They were picked by a fixed rule (spread across the probability range) to show caught and missed bankruptcies, false alarms and correct negatives, so their mix is not an error rate.

Run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Results

Evaluated on a held-out test set (1,364 companies, 44 actually bankrupt — the real class imbalance, untouched by resampling):

| Model | Accuracy | Bankrupt Precision | Bankrupt Recall | Bankrupt F1 |
|---|---|---|---|---|
| Always predict "not bankrupt" (baseline) | 96.8% | — | 0% | — |
| **Random Forest (deployed)** | 95.9% | 40.3% | **56.8%** | 47.2% |
| AdaBoost | 92.2% | 23.7% | 63.6% | 34.6% |

Hyperparameters for both models were chosen by 5-fold grid search (see notebook) — `n_estimators=200, max_depth=None` for Random Forest, `n_estimators=200, learning_rate=1.0` for AdaBoost.

**Why lower accuracy than the naive baseline is the right trade-off:** always predicting "not bankrupt" scores 96.8% accuracy by doing nothing useful. Random Forest gives up ~1 point of accuracy to catch 57% of actual bankruptcies instead of 0% — for a bankruptcy screener, recall on the minority class is what matters, not overall accuracy. AdaBoost has higher recall (64%) but far worse precision (roughly 3 in 4 flags is a false alarm, vs. 3 in 5 for Random Forest), which is why Random Forest — the better F1 — is the deployed model.

Top predictive features (Random Forest importance): **Borrowing dependency**, **Net Income to Total Assets**, **Persistent EPS (last 4 seasons)**, **After-tax net Interest Rate**, **Liability to Equity**, **Debt ratio**, **Net worth/Assets** — consistent with corporate-finance theory (leverage and profitability ratios dominate).

## Can a better threshold or model help?

The result is inconclusive, so the shipped Random Forest at 0.5 stays. `compare_v2.py` picked a model and flag threshold by stratified 5-fold cross-validation on the training part (scaler and SMOTE inside each fold, hyperparameters as above); all numbers are in [`model/results_v2.json`](model/results_v2.json).

| Candidate (cross-validation) | Mean average precision (std over folds) | Best-F1 threshold | Out-of-fold F1 |
|---|---|---|---|
| Random Forest + SMOTE (shipped) | 0.360 (0.055) | 56.0% | 0.420 |
| AdaBoost + SMOTE | 0.358 (0.018) | 53.6% | 0.392 |
| Random Forest, class-weighted, no SMOTE | 0.389 (0.081) | 46.5% | 0.426 |

Cross-validation picks the class-weighted forest, by less than the spread between folds. On the test part (brackets are 95% bootstrap intervals, 2,000 resamples of test rows):

| Model, flag threshold | Precision | Recall | F1 | Average precision | TN / FP / FN / TP |
|---|---|---|---|---|---|
| Random Forest + SMOTE, 0.5 (shipped) | 40.3% (28.2–52.5) | 56.8% (41.4–71.4) | 47.2% (34.7–58.2) | 0.494 (0.353–0.638) | 1283 / 37 / 19 / 25 |
| Random Forest + SMOTE, 56.0% | 40.7% (27.9–53.5) | 50.0% (34.5–64.6) | 44.9% (31.7–56.3) | 0.494 | 1288 / 32 / 22 / 22 |
| AdaBoost + SMOTE, 0.5 | 23.7% (16.4–31.8) | 63.6% (49.1–77.1) | 34.6% (25.2–43.8) | 0.353 (0.226–0.491) | 1230 / 90 / 16 / 28 |
| AdaBoost + SMOTE, 53.6% | 30.8% (16.7–45.9) | 27.3% (14.3–40.5) | 28.9% (15.6–40.9) | 0.353 | 1293 / 27 / 32 / 12 |
| Random Forest, class-weighted, 0.5 | 51.3% (35.1–66.7) | 45.5% (30.3–60.5) | 48.2% (34.1–61.0) | 0.473 (0.334–0.642) | 1301 / 19 / 24 / 20 |
| Random Forest, class-weighted, 46.5% | 50.0% (35.1–65.0) | 50.0% (34.5–64.6) | 50.0% (36.4–62.2) | 0.473 (0.334–0.642) | 1298 / 22 / 22 / 22 |

The class-weighted forest at 46.5% led in cross-validation but not on the test part, where average precision is a tie (-0.021, paired 95% interval -0.088 to +0.055). A tie keeps the shipped model, although this reused test split is weak evidence either way. Its precision is higher (+9.7 points, +2.7 to +17.9); the lower recall (-6.8 points, -15.2 to 0.0) and the F1 change (+2.8 points, -4.0 to +8.9) are within noise.

Two cautions:

- **The test split is not fresh.** Its results had been reported before this comparison.
- The data span 1999–2009 and the rows may be yearly records of the same companies. The public file has no company or year column, so a company could be in both train and test, and that cannot be checked or fixed here.

## Tech Stack

- **Python**, **Jupyter Notebook**
- **scikit-learn** — RandomForestClassifier, AdaBoostClassifier, GridSearchCV
- **imbalanced-learn** — SMOTE
- **Streamlit** — interactive demo
- **pandas / NumPy** — data handling
- **Matplotlib / seaborn** — EDA and feature-importance plots

## Dataset

Source: [Company Bankruptcy Prediction — Kaggle](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction), originally from the **Taiwan Economic Journal**, covering listed companies from 1999–2009. 95 financial ratios per company and a binary bankruptcy label defined by Taiwan Stock Exchange regulations.

## Project Structure

```
BankruptWatch/
├── dataset/
│   └── BankruptData.csv              # TEJ financial ratios (6,819 rows)
├── notebooks/
│   └── BankruptWatch.ipynb           # EDA, correct SMOTE pipeline, RF vs AdaBoost, evaluation
├── model/
│   ├── model.pkl                     # Trained Random Forest (deployed in app.py)
│   ├── scaler.pkl                    # StandardScaler fit on the training fold
│   ├── feature_names.pkl             # Column order the model expects
│   ├── feature_medians.pkl           # Training-set medians (demo app defaults)
│   ├── results.json                  # Evaluation metrics for both models
│   ├── example_companies.csv         # Test rows shown in the demo
│   └── results_v2.json               # Model/threshold comparison
├── train.py                          # Standalone training script (regenerates model/)
├── compare_v2.py                     # Model/threshold comparison and demo example rows
├── app.py                            # Streamlit demo
├── test_app.py                       # Checks examples and app against the saved model
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting Started

**1. Clone the repo**

```bash
git clone https://github.com/aljuhaeda/BankruptWatch.git
cd BankruptWatch
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the demo**

```bash
streamlit run app.py
```

**4. (Optional) Retrain the model**

```bash
python train.py
```

**5. (Optional) Explore the full notebook**

```bash
jupyter notebook notebooks/BankruptWatch.ipynb
```

Run all cells to reproduce the EDA, correct SMOTE pipeline, grid-search-tuned model comparison, and evaluation.

## Notes on Fixes Since the Original Version

This project previously reported "92% accuracy with SMOTE" — a number that didn't actually match anything in the notebook. Digging in surfaced several real issues, now fixed:

- **The notebook couldn't run outside the original Kaggle session.** Data was loaded from `../input/company-bankruptcy-prediction/data.csv`, a Kaggle-only mount path, and `pandas` was never actually imported before its first use — anyone cloning the repo hit an immediate error.
- **SMOTE was applied but never used.** An early "Oversampling" section ran SMOTE on the full dataset, but the actual model-training section reloaded the raw, untouched, ~97/3 imbalanced data and never referenced the SMOTE output. The reported ~96% accuracy numbers came from models never exposed to a balanced training set.
- **No precision/recall/F1 was ever computed.** With only accuracy reported on a 97/3 imbalanced test set, there was no way to tell whether the model caught any bankruptcies at all. (It's now confirmed it barely did — see Results.)
- **A `matplotlib` API change broke one of the EDA plots** (`boxplot(labels=...)` was renamed to `tick_labels`).

The notebook, `train.py`, and this README now reflect a pipeline that splits before resampling (avoiding data leakage), applies SMOTE to the training fold only, and reports the metrics that actually matter for an imbalanced classification problem.

## Limitations

- **Small positive class** (44 bankrupt companies in the test set) — precision/recall estimates have real uncertainty at this sample size.
- **40.3% precision** means roughly 3 in 5 bankruptcy flags are false alarms — appropriate for a low-cost screening tool, not for automated decisions.
- **Static financial ratios only**, no time-series trend data — the model can't see a company's trajectory, only a snapshot.
- Not a financial advisory tool; see the in-app disclaimer.

## License

MIT. See [LICENSE](LICENSE).

## Author

**Zul Iflah Al Juhaeda** — [LinkedIn](https://linkedin.com/in/aljuhaeda) · [GitHub](https://github.com/aljuhaeda)
