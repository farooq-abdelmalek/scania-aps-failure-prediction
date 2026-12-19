"""Reproduce the fixed Random Forest holdout evaluation without running the search."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SEED = 42
THRESHOLD = 0.04


def load_training_data(directory):
    features = pd.read_csv(directory / "X_train.csv")
    labels = pd.read_csv(directory / "y_train.csv")
    if "Id" in features or not labels["Id"].equals(pd.Series(range(len(features)))):
        raise ValueError("Expected features without Id and labels in consecutive zero-based order.")
    target = labels["Prediction"].map({"neg": 0, "pos": 1})
    if target.isna().any():
        raise ValueError("Expected only neg and pos labels.")
    return features, target


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=4,
        ),
    )


def evaluate(y_true, scores):
    predictions = (scores > THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "Balanced accuracy": balanced_accuracy_score(y_true, predictions),
        "APS recall": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "True positives": int(tp),
        "False negatives": int(fn),
        "False positives": int(fp),
        "Reference cost": int(500 * fn + 10 * fp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    X, y = load_training_data(args.data_dir)
    X_dev, X_holdout, y_dev, y_holdout = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    model = build_model()
    model.fit(X_dev, y_dev)
    scores = model.predict_proba(X_holdout)[:, 1]
    for name, value in evaluate(y_holdout, scores).items():
        print(f"{name}: {value}" if isinstance(value, int) else f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
