"""
Train a CICIDS2017 Random Forest on the selected 20 live-extractable features.

Run from project root:
  python tools/train_live_model.py

This is a candidate live model. Its feature definitions must be validated
against CICFlowMeter and independent traffic captures before operational use.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score,
                             f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cicids2017"
OUT_DIR = ROOT / "models" / "cicids2017"
RANDOM_STATE = 42
MAX_PER_CLASS = 100_000

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "SYN Flag Count",
    "ACK Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "URG Flag Count",
]

def norm(s):
    return re.sub(r"\s+", " ", str(s).replace("\ufeff", "").strip())

def find_required_columns(path):
    header = pd.read_csv(path, nrows=0, encoding_errors="replace")
    mapping = {norm(c): c for c in header.columns}
    missing = [c for c in FEATURES + ["Label"] if c not in mapping]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return [mapping[c] for c in FEATURES + ["Label"]]

def load_data():
    paths = sorted(DATA_DIR.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CICIDS2017 CSV files found in {DATA_DIR}")
    parts = []
    for path in paths:
        print(f"Reading selected features: {path.name}", flush=True)
        usecols = find_required_columns(path)
        frame = pd.read_csv(path, usecols=usecols, low_memory=False,
                            encoding_errors="replace")
        frame.columns = [norm(c) for c in frame.columns]
        frame["Label"] = frame["Label"].astype(str).str.strip()
        frame = frame[frame["Label"].ne("") & frame["Label"].ne("nan")]
        frame["target"] = (frame["Label"].str.upper() != "BENIGN").astype("int8")
        frame = frame.drop(columns=["Label"])
        for col in FEATURES:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
        frame = frame.dropna(subset=FEATURES, how="all")
        parts.append(frame)

    data = pd.concat(parts, ignore_index=True)
    data = data.drop_duplicates()
    sampled = []
    for cls in (0, 1):
        group = data[data.target == cls]
        if len(group) > MAX_PER_CLASS:
            group = group.sample(MAX_PER_CLASS, random_state=RANDOM_STATE)
        sampled.append(group)
    data = pd.concat(sampled, ignore_index=True)
    data = data.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    if data.target.nunique() != 2:
        raise ValueError(f"Expected both classes; got {data.target.value_counts().to_dict()}")
    return data

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    X, y = data[FEATURES], data["target"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=180, max_depth=24, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE
        ))
    ])
    print(f"\nRows: {len(data):,}; features: {len(FEATURES)}")
    print("Training 20-feature Random Forest...", flush=True)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if tn + fp else 0.0
    metrics = {
        "dataset": "CICIDS2017 public mirror c01dsnap/CIC-IDS2017",
        "target_mapping": {"BENIGN": 0, "all_non_BENIGN_labels": 1},
        "rows_used": int(len(data)),
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision_attack": float(precision_score(y_test, pred, zero_division=0)),
            "recall_attack": float(recall_score(y_test, pred, zero_division=0)),
            "f1_attack": float(f1_score(y_test, pred, zero_division=0)),
            "false_positive_rate": float(fpr),
            "confusion_matrix_labels": ["BENIGN", "ATTACK"],
            "confusion_matrix": cm.tolist()
        },
        "split": "stratified random 80/20; not cross-day validation",
        "feature_parity_warning": (
            "Selected CICIDS2017 columns are candidates for live extraction. "
            "Scapy-derived packet lengths, flow direction, timeout and rates "
            "must be compared with CICFlowMeter before deployment."
        )
    }
    joblib.dump(model, OUT_DIR / "live_compatible_rf.joblib")
    (OUT_DIR / "live_feature_columns.json").write_text(
        json.dumps(FEATURES, indent=2), encoding="utf-8")
    (OUT_DIR / "live_model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== 20-FEATURE TEST RESULTS ===")
    print(classification_report(y_test, pred, labels=[0, 1],
                                target_names=["BENIGN", "ATTACK"], zero_division=0))
    print("Confusion matrix (true rows; BENIGN, ATTACK):")
    print(cm)
    print(f"False-positive rate: {fpr:.6f}")
    print("\nSaved:")
    print(OUT_DIR / "live_compatible_rf.joblib")
    print(OUT_DIR / "live_feature_columns.json")
    print(OUT_DIR / "live_model_metrics.json")
    print("\nThis is not yet approved for live deployment; validate feature parity first.")

if __name__ == "__main__":
    main()
