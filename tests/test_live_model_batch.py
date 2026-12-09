import unittest

from sentinel.live_model import LiveCICIDSModel


class FakeClassifier:
    classes_ = [0, 1]


class FakePipeline:
    named_steps = {"classifier": FakeClassifier()}

    def __init__(self):
        self.predict_calls = 0
        self.proba_calls = 0
        self.last_frame = None

    def predict(self, frame):
        self.predict_calls += 1
        self.last_frame = frame
        return [0, 1][:len(frame)]

    def predict_proba(self, frame):
        self.proba_calls += 1
        return [[0.8, 0.2], [0.1, 0.9]][:len(frame)]


class LiveModelBatchTests(unittest.TestCase):
    def setUp(self):
        self.model = LiveCICIDSModel.__new__(LiveCICIDSModel)
        self.model.features = ["a", "b"]
        self.model.model = FakePipeline()
        # Deliberately do not set _attack_index: prediction must remain
        # compatible with older tests/integrations that bypass __init__.

    def test_batch_returns_one_result_per_input(self):
        result = self.model.predict_many([{"a": 1, "b": 2}, {"a": 3, "b": 4}])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["prediction"], "BENIGN")
        self.assertEqual(result[1]["prediction"], "ATTACK")
        self.assertAlmostEqual(result[1]["attack_probability"], 0.9)
        self.assertEqual(self.model.model.predict_calls, 1)
        self.assertEqual(self.model.model.proba_calls, 1)

    def test_empty_batch(self):
        self.assertEqual(self.model.predict_many([]), [])
        self.assertEqual(self.model.model.predict_calls, 0)

    def test_batch_rejects_missing_feature(self):
        with self.assertRaises(ValueError):
            self.model.predict_many([{"a": 1}, {"a": 2, "b": 3}])

    def test_single_predict_is_backward_compatible(self):
        result = self.model.predict({"a": 1, "b": 2})
        self.assertEqual(result["prediction"], "BENIGN")


if __name__ == "__main__":
    unittest.main()
