import tempfile
import unittest
from pathlib import Path

from sentinel.phase3_capture import Phase3LiveCapture
from sentinel.phase3_store import Phase3Store


class FakeModel:
    def predict(self, features):
        return {
            "prediction": "BENIGN",
            "prediction_label": 0,
            "attack_probability": 0.12,
        }


class Phase3PipelineTests(unittest.TestCase):
    def test_store_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Phase3Store(Path(temp) / "phase3.db")
            record = {
                "timestamp": 123.0,
                "src_ip": "192.0.2.1",
                "src_port": 50000,
                "dst_ip": "198.51.100.2",
                "dst_port": 443,
                "protocol": "TCP",
                "prediction": "BENIGN",
                "prediction_label": 0,
                "attack_probability": 0.12,
                "features": {"Flow Duration": 1000.0},
            }
            store.insert_prediction(record)
            rows = store.recent_predictions(10)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["prediction"], "BENIGN")
            self.assertEqual(rows[0]["features"]["Flow Duration"], 1000.0)

    def test_feature_validation_rejects_missing_features(self):
        with self.assertRaises(ValueError):
            Phase3LiveCapture._validate_features({"Flow Duration": 1.0})

    def test_feature_validation_rejects_infinity(self):
        from sentinel.live_features import LIVE_FEATURES
        values = {name: 0.0 for name in LIVE_FEATURES}
        values["Flow Duration"] = float("inf")
        with self.assertRaises(ValueError):
            Phase3LiveCapture._validate_features(values)


if __name__ == "__main__":
    unittest.main()
