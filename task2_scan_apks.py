# task2_scan_apks.py
# CYB Assignment 2 - Task 2
# - Load saved model(s) from Task 1 (joblib dict payload)
# - Extract permissions and API call tokens from APKs using Androguard
# - Build feature vectors using the exact feature_names saved in Task 1
# - Predict malware/benign for each APK
# - Compute Task 2 metrics using folder_label as proxy ground truth:
#     malware-samples -> S
#     vulnerable-samples -> B
# - Save CSV + JSON report

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import joblib
from tqdm import tqdm

from androguard.misc import AnalyzeAPK

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def try_quiet_logs():
    """
    Some Androguard installs crash if using androguard.util.set_log("ERROR")
    due to loguru handler issues. This safely quiets logs without crashing.
    """
    try:
        from loguru import logger
        try:
            logger.remove()  # remove all handlers
        except Exception:
            pass
        logger.add(lambda _: None, level="ERROR")  # swallow logs
    except Exception:
        pass


def normalize_permission(p: str) -> str:
    """
    Convert android.permission.INTERNET -> INTERNET
    """
    p = str(p).strip()
    if p.lower().startswith("android.permission."):
        return p.split(".")[-1]
    return p.split(".")[-1]


def dalvik_to_java_class(s: str) -> str:
    """
    Landroid/content/pm/PackageInfo; -> android.content.pm.PackageInfo
    """
    s = str(s).strip()
    if s.startswith("L") and s.endswith(";"):
        s = s[1:-1]
    return s.replace("/", ".")


def extract_apk_features(apk_path: Path) -> tuple[set[str], set[str]]:
    """
    Extract:
      - perm_tokens: normalized permissions like INTERNET, SEND_SMS
      - api_tokens: multiple tokens to increase chance of matching dataset feature naming
    """
    try_quiet_logs()

    a, d, dx = AnalyzeAPK(str(apk_path))

    perms_raw = a.get_permissions() or []
    perm_tokens = {normalize_permission(p) for p in perms_raw}

    api_tokens: set[str] = set()
    try:
        # androguard v4.x
        for api in dx.get_android_api_usage():
            cls_java = dalvik_to_java_class(getattr(api, "class_name", ""))
            meth = ""
            try:
                meth = str(api.get_method().name)
            except Exception:
                meth = ""

            if cls_java:
                api_tokens.add(cls_java)
            if meth:
                api_tokens.add(meth)
            if cls_java and meth:
                api_tokens.add(f"{cls_java}.{meth}")
                api_tokens.add(f"{cls_java} -> {meth}")
    except Exception:
        # If API extraction fails, keep permissions only
        pass

    return perm_tokens, api_tokens


def list_apks(root: Path) -> list[Path]:
    return sorted([p for p in root.rglob("*.apk") if p.is_file()])


def guess_folder_label(apk_path: Path) -> str | None:
    """
    Proxy labels from Quark apk-samples structure:
      malware-samples -> S
      vulnerable-samples -> B
    """
    parent = apk_path.parent.name.lower()
    if "malware" in parent:
        return "S"
    if "vulnerable" in parent:
        return "B"
    return None


def build_vector(feature_names: list[str], perm_tokens: set[str], api_tokens: set[str]) -> pd.DataFrame:
    present = set()
    present |= perm_tokens
    present |= api_tokens
    row = {c: 1 if c in present else 0 for c in feature_names}
    return pd.DataFrame([row], columns=feature_names)


def compute_task2_metrics(df: pd.DataFrame) -> dict | None:
    """
    Compute metrics using folder_label as ground truth.
    Ignore rows without labels or errors.
    """
    if df.empty:
        return None

    df_eval = df.dropna(subset=["folder_label", "prediction"])
    df_eval = df_eval[df_eval["prediction"].isin(["S", "B"])]
    df_eval = df_eval[df_eval["folder_label"].isin(["S", "B"])]

    if df_eval.empty:
        return None

    y_true = df_eval["folder_label"]
    y_pred = df_eval["prediction"]

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        pos_label="S",
        average="binary",
        zero_division=0,
    )

    return {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "n_samples": int(len(df_eval)),
        "note": "labels come from folder names (proxy ground truth)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task1_report", type=str, default="artifacts_task1/task1_report.json")
    ap.add_argument("--apk_root", type=str, default="apk-samples")
    ap.add_argument("--out_dir", type=str, default="artifacts_task2")
    ap.add_argument("--use", type=str, default="best", choices=["best", "all"])
    args = ap.parse_args()

    report_path = Path(args.task1_report)
    if not report_path.exists():
        raise FileNotFoundError("Task 1 report not found. Run task1_train.py first.")

    report = json.loads(report_path.read_text(encoding="utf-8"))

    if args.use == "best":
        model_paths = [Path(report["best_model"]["model_path"])]
    else:
        model_paths = [Path(r["model_path"]) for r in report["results"]]

    # Load dict payloads saved in Task 1
    bundles = [joblib.load(p) for p in model_paths]

    apk_root = Path(args.apk_root)
    apks = list_apks(apk_root)
    if not apks:
        raise FileNotFoundError(f"No apks found under {apk_root}. Did you clone apk-samples repo?")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for apk in tqdm(apks, desc="Scanning APKs"):
        folder_label = guess_folder_label(apk)

        # keep running even if one apk fails
        try:
            perm_tokens, api_tokens = extract_apk_features(apk)
        except Exception as e:
            rows.append({
                "apk": str(apk),
                "folder_label": folder_label,
                "algo": None,
                "feature_set": None,
                "prediction": "ERROR",
                "score": None,
                "n_perm_found": None,
                "n_api_tokens_found": None,
                "error": str(e),
            })
            continue

        for b in bundles:
            x = build_vector(b["feature_names"], perm_tokens, api_tokens)
            pred = b["model"].predict(x)[0]

            score = None
            try:
                s = b["model"].decision_function(x)
                score = float(s[0]) if hasattr(s, "__len__") else float(s)
            except Exception:
                try:
                    proba = b["model"].predict_proba(x)
                    score = float(proba[0, 1])
                except Exception:
                    score = None

            rows.append({
                "apk": str(apk),
                "folder_label": folder_label,
                "algo": b["algo"],
                "feature_set": b["feature_set"],
                "prediction": str(pred),
                "score": score,
                "n_perm_found": int(len(perm_tokens)),
                "n_api_tokens_found": int(len(api_tokens)),
                "error": None,
            })

    df = pd.DataFrame(rows)

    # Metrics using proxy labels
    metrics = compute_task2_metrics(df)

    out_csv = out_dir / "task2_results.csv"
    out_json = out_dir / "task2_results.json"

    df.to_csv(out_csv, index=False)

    summary = {
        "task": "task2",
        "apk_root": str(apk_root),
        "n_apks": len(apks),
        "models_used": [str(p) for p in model_paths],
        "metrics": metrics,
        "results_csv": str(out_csv),
        "results_json": str(out_json),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Task 2 done")
    print("CSV saved:", out_csv)
    print("JSON saved:", out_json)

    print("\nPrediction counts:")
    if "prediction" in df.columns:
        print(df["prediction"].value_counts(dropna=False).to_string())

    if metrics is not None:
        print("\nTask 2 metrics (folder based labels):")
        for k, v in metrics.items():
            print(f"{k}: {v}")
    else:
        print("\nNo valid samples for metric computation (missing folder labels or all errors).")


if __name__ == "__main__":
    main()
