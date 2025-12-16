# task1_train.py
# CYB Assignment 2 - Task 1
# - Load Drebin CLEAN CSV
# - Read feature categories CSV to get: permissions + API call signature feature names
# - 80/20 train-test split
# - Train 2 classic ML algorithms (Linear SVM, Logistic Regression)
# - For each algorithm train 2 feature sets: (perm) and (perm+api)
# - Report accuracy, precision, recall, f1
# - Save all trained models + feature list to disk (joblib) as plain dicts (no custom class)

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def read_feature_lists(features_categories_csv: Path) -> tuple[list[str], list[str]]:
    """
    Returns (permissions_features, api_call_features) based on the category column text:
      - "Manifest Permission"
      - "API call signature"
    """
    df = pd.read_csv(features_categories_csv)

    feat_col = df.columns[0]
    # category column is usually the second column, but keep it robust
    cat_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]

    df[feat_col] = df[feat_col].astype(str)
    df[cat_col] = df[cat_col].astype(str)

    perms = (
        df[df[cat_col].str.contains("Manifest Permission", case=False, na=False)][feat_col]
        .dropna()
        .unique()
        .tolist()
    )
    apis = (
        df[df[cat_col].str.contains("API call signature", case=False, na=False)][feat_col]
        .dropna()
        .unique()
        .tolist()
    )

    return sorted(perms), sorted(apis)


def load_dataset(drebin_csv: Path) -> tuple[pd.DataFrame, pd.Series, str]:
    """
    Loads Drebin CLEAN dataset CSV.
    Finds the label column from common names or uses the last column.
    Ensures features are numeric 0/1 (or 0/1-ish).
    """
    df = pd.read_csv(drebin_csv)

    candidates = ["class", "Class", "label", "Label", "y", "Y"]
    label_col = next((c for c in candidates if c in df.columns), df.columns[-1])

    y = df[label_col].astype(str)
    X = df.drop(columns=[label_col])

    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0).astype("int8")

    return X, y, label_col


def compute_metrics(y_true, y_pred, positive_label: str = "S") -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=positive_label, average="binary", zero_division=0
    )
    return {
        "accuracy": acc,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }


def make_models(seed: int) -> dict[str, object]:
    """
    Two classic ML algorithms for sparse high-dimensional data:
      - Linear SVM (LinearSVC)
      - Logistic Regression
    """
    svm = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LinearSVC(random_state=seed)),
    ])

    logreg = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            random_state=seed,
        )),
    ])

    return {"svm": svm, "logreg": logreg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drebin_csv", type=str, default="data/drebin-215-dataset-5555malware-9476-benign.CLEAN.csv")
    ap.add_argument("--features_categories_csv", type=str, default="data/dataset-features-categories.csv")
    ap.add_argument("--out_dir", type=str, default="artifacts_task1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.20)
    ap.add_argument("--positive_label", type=str, default="S")
    args = ap.parse_args()

    drebin_csv = Path(args.drebin_csv)
    features_categories_csv = Path(args.features_categories_csv)

    out_dir = Path(args.out_dir)
    models_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y, label_col = load_dataset(drebin_csv)
    perm_feats, api_feats = read_feature_lists(features_categories_csv)

    feature_sets = {
        "perm": perm_feats,
        "perm_api": sorted(set(perm_feats + api_feats)),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    models = make_models(args.seed)

    results = []
    best = None

    for algo_name, estimator in models.items():
        for fs_name, fs_cols in feature_sets.items():
            # ensure all selected columns exist
            missing = [c for c in fs_cols if c not in X.columns]
            if missing:
                raise ValueError(
                    f"Dataset is missing {len(missing)} expected feature columns. "
                    f"Example missing columns: {missing[:10]}"
                )

            Xtr = X_train[fs_cols]
            Xte = X_test[fs_cols]

            estimator.fit(Xtr, y_train)
            preds = estimator.predict(Xte)

            metrics = compute_metrics(y_test, preds, positive_label=args.positive_label)

            # IMPORTANT: save plain dict, not a custom class
            payload = {
                "algo": algo_name,
                "feature_set": fs_name,
                "feature_names": fs_cols,
                "label_col": label_col,
                "model": estimator,
            }

            model_path = models_dir / f"{algo_name}__{fs_name}.joblib"
            joblib.dump(payload, model_path)

            row = {
                "algo": algo_name,
                "feature_set": fs_name,
                "model_path": str(model_path),
                "metrics": metrics,
            }
            results.append(row)

            if best is None or row["metrics"]["f1"] > best["metrics"]["f1"]:
                best = row

    report = {
        "task": "task1",
        "dataset": {
            "drebin_csv": str(drebin_csv),
            "features_categories_csv": str(features_categories_csv),
            "n_rows": int(X.shape[0]),
            "n_features_total": int(X.shape[1]),
            "label_col": label_col,
        },
        "feature_sets": {
            "perm_count": len(feature_sets["perm"]),
            "perm_api_count": len(feature_sets["perm_api"]),
        },
        "results": results,
        "best_model": best,
    }

    report_path = out_dir / "task1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Task 1 done")
    print("Report saved:", report_path)
    print("Models saved in:", models_dir)
    print("Best model:", best["model_path"])
    print("Best metrics:", best["metrics"])


if __name__ == "__main__":
    main()
