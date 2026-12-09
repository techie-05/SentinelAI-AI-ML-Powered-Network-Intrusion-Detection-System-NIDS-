"""
SentinelAI - CICIDS2017 binary intrusion-classification training pipeline.

Run from the SentinelAI_Phase1 project root:
  python tools/train_cicids2017.py

The script:
- reads CSV files from data/cicids2017
- standardizes column names and labels
- removes duplicate rows and invalid numeric values
- excludes identifiers / IPs / timestamps to reduce leakage
- makes a stratified train/test split
- caps each class for manageable laptop training
- trains a Random Forest and reports metrics
- saves the model and feature list under models/cicids2017/

Important:
This is an offline benchmark model. It is not automatically compatible with
the live Scapy flow schema; feature mapping and live-vs-dataset validation
are required before integrating it into the dashboard.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cicids2017"
OUTPUT_DIR = ROOT / "models" / "cicids2017"
MAX_PER_CLASS = 100_000
RANDOM_STATE = 42


def normalize_column(name: str) -> str:
    name = str(name).replace("\ufeff", "").strip()
    return re.sub(r"\s+", " ", name)


def find_label_column(columns):
    for col in columns:
        if col.strip().lower() in {"label", "class", "attack"}:
            return col
    raise ValueError("Could not find a Label column in the CSV files.")


def load_dataset() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {DATA_DIR}. Put the eight CICIDS2017 CSVs there."
        )

    frames = []
    for file in files:
        print(f"Reading: {file.name}", flush=True)
        # low_memory=False avoids mixed-type chunk inference; use only CSVs.
        frame = pd.read_csv(file, low_memory=False, encoding_errors="replace")
        frame.columns = [normalize_column(c) for c in frame.columns]
        label_col = find_label_column(frame.columns)
        frame = frame.rename(columns={label_col: "Label"})
        frames.append(frame)

    # Some CICIDS mirrors have slightly different columns between files.
    data = pd.concat(frames, ignore_index=True, sort=False)
    data.columns = [normalize_column(c) for c in data.columns]
    data["Label"] = data["Label"].astype(str).str.strip()
    data = data[data["Label"].notna() & (data["Label"] != "")].copy()

    # Normalize labels into binary classes while preserving original labels
    # in the raw source files (the model's target is BENIGN vs ATTACK).
    data["target"] = np.where(data["Label"].str.upper() == "BENIGN", 0, 1)

    # Convert all candidate features to numeric. Identifiers are removed below.
    drop_exact = {
        "Label", "target", "Flow ID", "Source IP", "Destination IP",
        "Src IP", "Dst IP", "Timestamp", "SimillarHTTP", "Inbound",
    }
    feature_cols = [c for c in data.columns if c not in drop_exact]
    X = data[feature_cols].copy()

    # CICIDS column headers occasionally contain leading/trailing spaces.
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    # Remove all-empty and constant columns; drop very sparse columns.
    keep = []
    for col in X.columns:
        non_null = X[col].notna().mean()
        if non_null >= 0.50 and X[col].nunique(dropna=True) > 1:
            keep.append(col)
    X = X[keep]

    if X.empty:
        raise ValueError("No usable numeric feature columns remain after cleaning.")

    cleaned = X.copy()
    cleaned["target"] = data["target"].to_numpy()
    cleaned = cleaned.dropna(subset=["target"])
    cleaned = cleaned.drop_duplicates()

    # Sample each class independently for practical training on a laptop.
    sampled = []
    for label in (0, 1):
        part = cleaned[cleaned["target"] == label]
        if len(part) > MAX_PER_CLASS:
            part = part.sample(MAX_PER_CLASS, random_state=RANDOM_STATE)
        sampled.append(part)
    result = pd.concat(sampled, ignore_index=True)
    result = result.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    if result["target"].nunique() != 2:
        raise ValueError(
            "Both BENIGN and ATTACK classes are required. "
            f"Found: {result['target'].value_counts().to_dict()}"
        )

    print("\nRows after cleaning/sampling:", len(result))
    print("Class counts (0=BENIGN, 1=ATTACK):")
    print(result["target"].value_counts().sort_index().to_string())
    print("Numeric features:", len(X.columns))
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    feature_cols = [c for c in data.columns if c != "target"]
    X = data[feature_cols]
    y = data["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])

    print("\nTraining Random Forest...", flush=True)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    metrics = {
        "dataset": "CICIDS2017 public mirror",
        "target_mapping": {"BENIGN": 0, "all_non_BENIGN_labels": 1},
        "rows_used": int(len(data)),
        "features": feature_cols,
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_attack": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
            "recall_attack": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
            "f1_attack": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
            "false_positive_rate": float(fpr),
            "confusion_matrix_labels": ["BENIGN", "ATTACK"],
            "confusion_matrix": cm.tolist(),
        },
        "split": "stratified random 80/20 after deduplication and per-class sampling; not a cross-day generalization test",
        "limitations": [
            "Random split can still share campaign/time characteristics across train and test.",
            "Binary ATTACK combines all non-BENIGN labels.",
            "Dataset features are CICFlowMeter features, not automatically identical to live Scapy features.",
            "Metrics are offline benchmark results, not live-network performance.",
        ],
    }

    model_path = OUTPUT_DIR / "random_forest_cicids2017.joblib"
    features_path = OUTPUT_DIR / "feature_columns.json"
    metrics_path = OUTPUT_DIR / "evaluation_metrics.json"
    joblib.dump(model, model_path)
    features_path.write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== TEST RESULTS ===")
    print(classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["BENIGN", "ATTACK"], zero_division=0
    ))
    print("Confusion matrix (rows=true, columns=predicted; BENIGN, ATTACK):")
    print(cm)
    print(f"False-positive rate: {fpr:.6f}")
    print("\nSaved:")
    print(model_path)
    print(features_path)
    print(metrics_path)
    print("\nNOTE: Do not integrate this model into live capture until feature parity is checked.")


if __name__ == "__main__":
    main()
