
"""
SentinelAI - Independent Friday holdout experiment.

Training: Monday through Thursday CICIDS2017.
Testing: Friday CICIDS2017 (DDoS, PortScan, Bot and BENIGN).

Does not overwrite the existing Phase 3 model.
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cicids2017"
OUT = ROOT / "models" / "cicids2017"

SEED = 42
MAX_TRAIN_PER_CLASS = 100_000
MAX_TEST_PER_LABEL = 20_000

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

TRAIN_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
]

TEST_FILES = [
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]


def normalize(value):
    return re.sub(
        r"\s+", " ", str(value).replace("\ufeff", "").strip()
    )


def load_file(filename):
    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(path)

    header = pd.read_csv(path, nrows=0, encoding_errors="replace")
    mapping = {normalize(c): c for c in header.columns}

    required = FEATURES + ["Label"]
    missing = [c for c in required if c not in mapping]

    if missing:
        raise ValueError(f"{filename}: missing columns {missing}")

    selected = [mapping[c] for c in required]

    frame = pd.read_csv(
        path,
        usecols=selected,
        low_memory=False,
        encoding_errors="replace",
    )

    frame.columns = [normalize(c) for c in frame.columns]
    frame["Label"] = frame["Label"].astype(str).str.strip()

    frame = frame[
        frame["Label"].ne("")
        & frame["Label"].ne("nan")
    ].copy()

    for feature in FEATURES:
        frame[feature] = pd.to_numeric(
            frame[feature], errors="coerce"
        )

    frame[FEATURES] = frame[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    frame = frame.dropna(subset=FEATURES, how="all")

    return frame


def main():
    print("Loading MONDAY-THURSDAY training data...")

    training_parts = []

    for filename in TRAIN_FILES:
        print("Reading:", filename, flush=True)
        frame = load_file(filename)
        training_parts.append(frame)

    train = pd.concat(training_parts, ignore_index=True)
    train = train.drop_duplicates()

    train["target"] = (
        train["Label"].str.upper() != "BENIGN"
    ).astype("int8")

    sampled = []

    for cls in (0, 1):
        group = train[train["target"] == cls]

        if len(group) > MAX_TRAIN_PER_CLASS:
            group = group.sample(
                MAX_TRAIN_PER_CLASS,
                random_state=SEED,
            )

        sampled.append(group)

    train = pd.concat(sampled, ignore_index=True)

    if train["target"].nunique() != 2:
        raise ValueError("Training data does not contain both classes.")

    print("\nTraining rows:", len(train))
    print("Training class counts:")
    print(train["target"].value_counts().to_dict())

    print("\nLoading independent FRIDAY test data...")

    test_parts = []

    for filename in TEST_FILES:
        print("Reading:", filename, flush=True)
        frame = load_file(filename)
        frame["Source_File"] = filename
        test_parts.append(frame)

    test = pd.concat(test_parts, ignore_index=True)

    test["target"] = (
        test["Label"].str.upper() != "BENIGN"
    ).astype("int8")

    # Sample independently within each original Friday label.
    sampled_test = []

    for label, group in test.groupby("Label"):
        if len(group) > MAX_TEST_PER_LABEL:
            group = group.sample(
                MAX_TEST_PER_LABEL,
                random_state=SEED,
            )

        sampled_test.append(group)

    test = pd.concat(sampled_test, ignore_index=True)

    print("\nFriday test rows:", len(test))
    print("Friday original-label distribution:")
    print(test["Label"].value_counts().to_dict())

    X_train = train[FEATURES]
    y_train = train["target"].astype(int)

    X_test = test[FEATURES]
    y_test = test["target"].astype(int)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=180,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )),
    ])

    print("\nTraining separate experimental model...", flush=True)
    model.fit(X_train, y_train)

    print("Evaluating on Friday holdout...", flush=True)

    predictions = model.predict(X_test)

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )
    tn, fp, fn, tp = cm.ravel()

    family_results = {}

    for label, group in test.groupby("Label"):
        indexes = group.index
        actual = group["target"].astype(int)
        predicted = pd.Series(
            predictions, index=test.index
        ).loc[indexes]

        if int(actual.iloc[0]) == 0:
            family_results[label] = {
                "type": "BENIGN",
                "rows": int(len(group)),
                "false_positive_rate": float(
                    (predicted == 1).mean()
                ),
            }
        else:
            family_results[label] = {
                "type": "ATTACK",
                "rows": int(len(group)),
                "attack_detection_recall": float(
                    (predicted == 1).mean()
                ),
            }

    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    metrics = {
        "experiment": "Friday independent holdout",
        "training_days": [
            "Monday", "Tuesday", "Wednesday", "Thursday"
        ],
        "test_day": "Friday",
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": FEATURES,
        "test_metrics": {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "attack_precision": float(
                precision_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "attack_recall": float(
                recall_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "attack_f1": float(
                f1_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "false_positive_rate": float(fpr),
            "confusion_matrix_labels": [
                "BENIGN", "ATTACK"
            ],
            "confusion_matrix": cm.tolist(),
        },
        "friday_label_results": family_results,
        "sampling": {
            "max_training_rows_per_binary_class":
                MAX_TRAIN_PER_CLASS,
            "max_test_rows_per_original_label":
                MAX_TEST_PER_LABEL,
            "random_state": SEED,
        },
        "limitations": [
            "Offline CICIDS2017 dataset evaluation only.",
            "Friday attack families are excluded from training.",
            "Not independent of the original CICIDS2017 collection.",
            "Does not establish live network detection accuracy.",
            "Flow feature parity must still be validated.",
        ],
    }

    OUT.mkdir(parents=True, exist_ok=True)

    model_path = OUT / "friday_holdout_rf.joblib"
    metrics_path = OUT / "friday_holdout_metrics.json"

    joblib.dump(model, model_path)

    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    print("\n========== FRIDAY HOLDOUT RESULTS ==========")
    print(json.dumps(metrics, indent=4))

    print("\nSeparate experiment files saved:")
    print(model_path)
    print(metrics_path)

    print("\nExisting Phase 3 model was not modified.")


if __name__ == "__main__":
    main()
