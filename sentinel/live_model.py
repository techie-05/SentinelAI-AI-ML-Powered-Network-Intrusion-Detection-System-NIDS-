"""Inference wrapper for the Phase 3 live-compatible Random Forest."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "cicids2017" / "live_compatible_rf.joblib"
FEATURES_PATH = ROOT / "models" / "cicids2017" / "live_feature_columns.json"


class LiveCICIDSModel:
    def __init__(self, model_path=MODEL_PATH, features_path=FEATURES_PATH):
        model_path = Path(model_path)
        features_path = Path(features_path)

        if not model_path.exists() or not features_path.exists():
            raise FileNotFoundError(
                "Live-compatible model not found. "
                "Run tools/train_live_model.py first."
            )

        self.model = joblib.load(model_path)
        self.features = json.loads(features_path.read_text(encoding="utf-8"))

        if not isinstance(self.features, list) or not self.features:
            raise ValueError("Invalid model feature metadata.")
        if len(self.features) != len(set(self.features)):
            raise ValueError("Duplicate feature names in model metadata.")

        classifier = self.model.named_steps.get("classifier")
        if classifier is None or not hasattr(classifier, "classes_"):
            raise ValueError("Model classifier metadata is invalid.")
        if 1 not in classifier.classes_:
            raise ValueError("Model does not contain the ATTACK class.")

    def _validated_rows(self, feature_dicts: Iterable[dict]) -> list[list[float]]:
        rows = []
        for row_index, feature_dict in enumerate(feature_dicts):
            if not isinstance(feature_dict, dict):
                raise TypeError(
                    f"Features at index {row_index} must be provided as a dictionary."
                )

            missing = [name for name in self.features if name not in feature_dict]
            if missing:
                raise ValueError(
                    f"Missing live model features at index {row_index}: {missing}"
                )

            values = []
            for name in self.features:
                try:
                    value = float(feature_dict[name])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Feature '{name}' at index {row_index} must contain a numeric value."
                    ) from None
                if not math.isfinite(value):
                    raise ValueError(
                        f"Feature '{name}' at index {row_index} must be finite."
                    )
                values.append(value)
            rows.append(values)
        return rows

    def predict_many(self, feature_dicts: Iterable[dict]) -> list[dict]:
        """Run one model prediction pass for a batch of flow-feature dictionaries."""
        rows = self._validated_rows(feature_dicts)
        if not rows:
            return []

        frame = pd.DataFrame(rows, columns=self.features)
        predictions = self.model.predict(frame)
        probabilities = self.model.predict_proba(frame)

        # Resolve this from the fitted classifier each call. This also keeps
        # compatibility with tests/integrations that construct via __new__.
        classifier = self.model.named_steps.get("classifier")
        if classifier is None or not hasattr(classifier, "classes_"):
            raise ValueError("Model classifier metadata is invalid.")
        classes = list(classifier.classes_)
        if 1 not in classes:
            raise ValueError("Model does not contain the ATTACK class.")
        attack_index = classes.index(1)

        if len(predictions) != len(rows) or len(probabilities) != len(rows):
            raise RuntimeError("Model returned an unexpected number of predictions.")

        results = []
        for prediction, probability_row in zip(predictions, probabilities):
            label = int(prediction)
            results.append({
                "prediction": "ATTACK" if label == 1 else "BENIGN",
                "prediction_label": label,
                "attack_probability": float(probability_row[attack_index]),
            })
        return results

    def predict(self, feature_dict: dict) -> dict:
        """Backward-compatible single-flow inference."""
        return self.predict_many([feature_dict])[0]
