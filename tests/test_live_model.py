
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from sentinel.live_features import LIVE_FEATURES
from sentinel.live_model import LiveCICIDSModel


class LiveModelTests(unittest.TestCase):

    def setUp(self):
        self.wrapper = LiveCICIDSModel.__new__(LiveCICIDSModel)
        self.wrapper.features = LIVE_FEATURES.copy()

        self.wrapper.model = Mock()
        self.wrapper.model.predict.return_value = np.array([1])
        self.wrapper.model.predict_proba.return_value = np.array([[0.15, 0.85]])

        self.wrapper.model.named_steps = {
            "classifier": Mock(classes_=np.array([0, 1]))
        }

        self.valid_features = {
            name: 1.0 for name in LIVE_FEATURES
        }

    def test_valid_attack_prediction(self):
        result = self.wrapper.predict(self.valid_features)

        self.assertEqual(result["prediction"], "ATTACK")
        self.assertEqual(result["prediction_label"], 1)
        self.assertAlmostEqual(result["attack_probability"], 0.85)

    def test_missing_feature_rejected(self):
        values = self.valid_features.copy()
        values.pop("Flow Duration")

        with self.assertRaises(ValueError):
            self.wrapper.predict(values)

    def test_feature_order_is_preserved(self):
        values = dict(reversed(list(self.valid_features.items())))

        self.wrapper.predict(values)

        frame = self.wrapper.model.predict.call_args[0][0]
        self.assertEqual(list(frame.columns), LIVE_FEATURES)

    def test_prediction_uses_attack_class_probability(self):
        self.wrapper.model.predict.return_value = np.array([0])
        self.wrapper.model.predict_proba.return_value = np.array([[0.92, 0.08]])

        result = self.wrapper.predict(self.valid_features)

        self.assertEqual(result["prediction"], "BENIGN")
        self.assertAlmostEqual(result["attack_probability"], 0.08)

    
    def test_nan_rejected(self):
        values = self.valid_features.copy()
        values["Flow Duration"] = float("nan")

        with self.assertRaises(ValueError):
            self.wrapper.predict(values)

    def test_infinity_rejected(self):
        values = self.valid_features.copy()
        values["Flow Duration"] = float("inf")

        with self.assertRaises(ValueError):
            self.wrapper.predict(values)

    def test_non_numeric_value_rejected(self):
        values = self.valid_features.copy()
        values["Flow Duration"] = "invalid"

        with self.assertRaises(ValueError):
            self.wrapper.predict(values)

    def test_none_value_rejected(self):
        values = self.valid_features.copy()
        values["Flow Duration"] = None

        with self.assertRaises(ValueError):
            self.wrapper.predict(values)



if __name__ == "__main__":
    unittest.main()
