"""
Would another model or flag threshold beat the shipped one? Picks both by
cross-validation on the training part, then scores each candidate on the test
part (already reported on before, so not a fresh test). Writes
model/results_v2.json; it saves no model. The result was a tie, so train.py
and model.pkl are unchanged.

Also writes model/example_companies.csv, the demo's "Real companies", from the
shipped model.pkl at 0.5:

    python compare_v2.py             # everything (several minutes)
    python compare_v2.py --examples  # only the example rows (seconds)
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "dataset", "BankruptData.csv")
MODEL_DIR = os.path.join(HERE, "model")
N_JOBS = 4
N_BOOT = 2000
OLD = "rf_smote"  # the shipped configuration

def pipeline(name):
    # Hyperparameters as shipped (grid-searched in the notebook).
    rf = dict(n_estimators=200, max_depth=None, random_state=42, n_jobs=N_JOBS)
    model = {
        "rf_smote": lambda: RandomForestClassifier(**rf),
        "adaboost_smote": lambda: AdaBoostClassifier(
            n_estimators=200, learning_rate=1.0, random_state=42
        ),
        "rf_balanced": lambda: RandomForestClassifier(class_weight="balanced", **rf),
    }[name]()
    steps = [("scaler", StandardScaler())]
    if name.endswith("_smote"):
        steps.append(("smote", SMOTE(random_state=42)))
    return Pipeline(steps + [("model", model)])


NAMES = {
    "rf_smote": "Random Forest + SMOTE",
    "adaboost_smote": "AdaBoost + SMOTE",
    "rf_balanced": "Random Forest, class-weighted",
}


def scores(y, proba, pred):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {"precision": p, "recall": r, "f1": f,
            "average_precision": average_precision_score(y, proba)}


def bootstrap(y, proba, pred, idx):
    rows = [scores(y[i], proba[i], pred[i]) for i in idx]
    return {k: np.percentile([r[k] for r in rows], [2.5, 97.5]).tolist() for k in rows[0]}


def pick_examples(y, proba, flagged):
    """Evenly spaced by probability within each outcome group (positions in the test part)."""
    groups = [("caught", flagged & (y == 1), 3), ("missed", ~flagged & (y == 1), 2),
              ("false alarm", flagged & (y == 0), 2), ("correct negative", ~flagged & (y == 0), 2)]
    picked = []
    for case, mask, k in groups:
        members = np.flatnonzero(mask)
        members = members[np.argsort(proba[members], kind="stable")]
        k = min(k, len(members))
        for pos in np.linspace(0, len(members) - 1, k).round().astype(int):
            picked.append((case, members[pos]))
    return picked


def load_split():
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    X = data.drop(columns=["Bankrupt?"])
    y = data["Bankrupt?"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def write_examples():
    _, X_test, _, y_test = load_split()
    model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    yt = y_test.to_numpy()
    X_scaled = scaler.transform(X_test)
    proba = model.predict_proba(X_scaled)[:, 1]
    picked = pick_examples(yt, proba, model.predict(X_scaled) == 1)  # flags as app.py does
    positions = [i for _, i in picked]
    examples = X_test.iloc[positions].copy()
    examples.insert(0, "csv_row", examples.index + 1)  # 1 = first data row
    examples.insert(1, "bankrupt", yt[positions])
    examples.insert(2, "case", [case for case, _ in picked])
    examples.to_csv(os.path.join(MODEL_DIR, "example_companies.csv"), index=False)
    print(f"Saved {len(examples)} example rows")


def main():
    X_train, X_test, y_train, y_test = load_split()
    yt = y_test.to_numpy()

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train))
    cv, oof_thresholds = {}, {}
    for name in NAMES:
        oof = np.zeros(len(X_train))
        aps = []
        for tr, va in folds:
            pipe = pipeline(name).fit(X_train.iloc[tr], y_train.iloc[tr])
            oof[va] = pipe.predict_proba(X_train.iloc[va])[:, 1]
            aps.append(average_precision_score(y_train.iloc[va], oof[va]))
        precision, recall, thresholds = precision_recall_curve(y_train, oof)
        precision, recall = precision[:-1], recall[:-1]
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        best = int(f1.argmax())
        oof_thresholds[name] = float(thresholds[best])
        cv[name] = {
            "fold_average_precision": aps,
            "mean_average_precision": float(np.mean(aps)),
            "std_average_precision": float(np.std(aps)),
            "oof_threshold": float(thresholds[best]),
            "oof_precision": float(precision[best]),
            "oof_recall": float(recall[best]),
            "oof_f1": float(f1[best]),
        }
        print(name, "CV AP %.4f +/- %.4f, threshold %.4f, OOF F1 %.4f" % (
            np.mean(aps), np.std(aps), thresholds[best], f1[best]))

    chosen = max(cv, key=lambda n: cv[n]["mean_average_precision"])
    threshold = oof_thresholds[chosen]
    print(f"Chosen: {chosen}, threshold {threshold}")

    idx = np.random.default_rng(42).integers(0, len(yt), (N_BOOT, len(yt)))
    test, probas, preds = {}, {}, {}
    for name in NAMES:
        pipe = pipeline(name).fit(X_train, y_train)
        proba = probas[name] = pipe.predict_proba(X_test)[:, 1]
        test[name] = {}
        for point, pred in (("at_0.5", pipe.predict(X_test)),
                            ("at_oof_threshold", (proba >= oof_thresholds[name]).astype(int))):
            preds[name, point] = pred
            test[name][point] = {
                "accuracy": accuracy_score(yt, pred),
                **scores(yt, proba, pred),
                "confusion_matrix": confusion_matrix(yt, pred).tolist(),
                "interval_95": bootstrap(yt, proba, pred, idx),
            }
            print(name, point, {k: round(v, 4) for k, v in scores(yt, proba, pred).items()})

    # Paired bootstrap: chosen model at its threshold minus the old model at 0.5.
    new = (probas[chosen], preds[chosen, "at_oof_threshold"])
    old = (probas[OLD], preds[OLD, "at_0.5"])
    diffs = [(scores(yt[i], new[0][i], new[1][i]), scores(yt[i], old[0][i], old[1][i])) for i in idx]
    point_new, point_old = scores(yt, *new), scores(yt, *old)
    difference = {
        k: {"value": point_new[k] - point_old[k],
            "interval_95": np.percentile([a[k] - b[k] for a, b in diffs], [2.5, 97.5]).tolist()}
        for k in point_new
    }

    old_now = test[OLD]["at_0.5"]
    reproduced = (round(old_now["precision"], 4), round(old_now["recall"], 4)) == (0.4032, 0.5682)
    if not reproduced:
        print("\n!!! OLD CONFIGURATION DID NOT REPRODUCE (expected precision 0.4032, "
              f"recall 0.5682; got {old_now['precision']:.4f}, {old_now['recall']:.4f}) !!!\n")

    summary = {
        "n_rows": len(X_train) + len(X_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_bankrupt_train": int(y_train.sum()),
        "n_bankrupt_test": int(yt.sum()),
        "baseline_accuracy": float(1 - yt.mean()),
        "names": NAMES,
        "old_model": OLD,
        "old_reproduced": reproduced,
        "chosen_model": chosen,
        "threshold": threshold,
        "bootstrap_resamples": N_BOOT,
        "cv": cv,
        "test": test,
        "chosen_minus_old": difference,
    }
    with open(os.path.join(MODEL_DIR, "results_v2.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results_v2.json to {MODEL_DIR}")
    write_examples()


if __name__ == "__main__":
    write_examples() if "--examples" in sys.argv else main()
