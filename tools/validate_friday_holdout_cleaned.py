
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
MODEL_DIR = ROOT / "models" / "cicids2017"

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

LABEL = "Label"
RANDOM_STATE = 42


def normalize(value):
    return re.sub(
        r"\s+", " ",
        str(value).replace("\ufeff", "").strip()
    )


def load_file(filename):
    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    print(f"Loading: {filename}")

    df = pd.read_csv(
        path,
        low_memory=False,
        encoding_errors="replace",
    )

    mapping = {normalize(c): c for c in df.columns}

    required = FEATURES + [LABEL]
    missing = [c for c in required if c not in mapping]

    if missing:
        raise ValueError(
            f"Missing columns in {filename}: {missing}"
        )

    df = df[[mapping[c] for c in required]].copy()
    df.columns = required

    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            df[feature], errors="coerce"
        )

    df[LABEL] = df[LABEL].astype(str).str.strip()

    original_rows = len(df)

    # Remove physically invalid negative-duration flows.
    negative_duration = int(
        (df["Flow Duration"] < 0).sum()
    )
    df = df[df["Flow Duration"] >= 0].copy()

    # Replace infinite feature values with NaN.
    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove rows where every selected feature is missing.
    all_missing = df[FEATURES].isna().all(axis=1).sum()
    df = df.dropna(
        subset=FEATURES, how="all"
    ).copy()

    print(
        f"  Original rows: {original_rows:,} | "
        f"Negative durations removed: {negative_duration:,} | "
        f"All-feature-missing removed: {all_missing:,} | "
        f"Remaining: {len(df):,}"
    )

    return df


def binary_target(labels):
    return (labels != "BENIGN").astype(int)


def main():
    print("=" * 75)
    print("SENTINELAI - CLEANED FRIDAY HOLDOUT VALIDATION")
    print("=" * 75)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- TRAINING DATA ----------------
    train_parts = []

    for filename in TRAIN_FILES:
        df = load_file(filename)
        train_parts.append(df)

    train = pd.concat(
        train_parts, ignore_index=True
    )

    train = train.drop_duplicates().reset_index(drop=True)

    train["target"] = binary_target(train[LABEL])

    print("\nTRAINING CLASS COUNTS")
    print(train["target"].value_counts().sort_index())

    # Balance training data as in the original experiment.
    balanced_parts = []

    for target in [0, 1]:
        part = train[train["target"] == target]

        if len(part) == 0:
            raise ValueError(
                f"No training records for class {target}"
            )

        balanced_parts.append(
            part.sample(
                n=min(100000, len(part)),
                random_state=RANDOM_STATE,
            )
        )

    train = pd.concat(
        balanced_parts, ignore_index=True
    ).sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    X_train = train[FEATURES]
    y_train = train["target"]

    print("\nFinal training rows:", f"{len(train):,}")
    print("Training labels:")
    print(y_train.value_counts().sort_index())

    # ---------------- FRIDAY TEST DATA ----------------
    test_parts = []

    for filename in TEST_FILES:
        df = load_file(filename)

        # Preserve original labels for per-family evaluation.
        for label, group in df.groupby(LABEL):
            test_parts.append(
                group.sample(
                    n=min(20000, len(group)),
                    random_state=RANDOM_STATE,
                )
            )

    test = pd.concat(
        test_parts, ignore_index=True
    )

    X_test = test[FEATURES]
    y_test = binary_target(test[LABEL])

    print("\nFRIDAY TEST LABEL COUNTS")
    print(test[LABEL].value_counts())

    print("\nTotal Friday test rows:", f"{len(test):,}")

    # ---------------- MODEL ----------------
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=180,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])

    print("\nTraining cleaned holdout model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # ---------------- OVERALL METRICS ----------------
    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "experiment": "cleaned_friday_holdout",
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "negative_duration_policy": "Removed from train and test",
        "infinity_policy": "Replaced with NaN; median imputation",
        "accuracy": float(accuracy_score(y_test, predictions)),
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
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "confusion_matrix_labels": ["BENIGN", "ATTACK"],
        "confusion_matrix": cm.tolist(),
        "confusion_counts": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
        "friday_label_results": {},
    }

    print("\n" + "=" * 65)
    print("CLEANED FRIDAY HOLDOUT RESULTS")
    print("=" * 65)

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Attack precision:  {metrics['attack_precision']:.4f}")
    print(f"Attack recall:     {metrics['attack_recall']:.4f}")
    print(f"Attack F1:         {metrics['attack_f1']:.4f}")
    print(f"False positive rate: {metrics['false_positive_rate']:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    # ---------------- PER-LABEL RESULTS ----------------
    print("\nPER-LABEL DETECTION RESULTS")

    for label in sorted(test[LABEL].unique()):
        mask = test[LABEL] == label
        actual = y_test[mask]
        predicted = predictions[mask]

        if label == "BENIGN":
            value = float((predicted == 1).mean())
            result = {
                "type": "BENIGN",
                "rows": int(mask.sum()),
                "false_positive_rate": value,
            }
            print(
                f"{label:<15} Rows={mask.sum():>7,} "
                f"False positives={value:.4f}"
            )
        else:
            value = float((predicted == 1).mean())
            result = {
                "type": "ATTACK",
                "rows": int(mask.sum()),
                "attack_detection_recall": value,
            }
            print(
                f"{label:<15} Rows={mask.sum():>7,} "
                f"Detection recall={value:.4f}"
            )

        metrics["friday_label_results"][label] = result

    # ---------------- FEATURE IMPORTANCE ----------------
    classifier = model.named_steps["classifier"]

    importance = sorted(
        zip(FEATURES, classifier.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )

    metrics["feature_importance"] = {
        name: float(value)
        for name, value in importance
    }

    print("\nTOP 10 FEATURE IMPORTANCES")

    for name, value in importance[:10]:
        print(f"{name:<40} {value:.6f}")

    # ---------------- SAVE SEPARATELY ----------------
    model_path = MODEL_DIR / "friday_holdout_cleaned_rf.joblib"
    metrics_path = MODEL_DIR / "friday_holdout_cleaned_metrics.json"

    joblib.dump(model, model_path)

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved cleaned experiment:")
    print(model_path)
    print(metrics_path)

    print("\nOriginal models were not modified.")
    print("CLEANED HOLDOUT EXPERIMENT COMPLETE.")


if __name__ == "__main__":
    main()
