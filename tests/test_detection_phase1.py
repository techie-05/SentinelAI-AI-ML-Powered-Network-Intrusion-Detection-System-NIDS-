import unittest
from unittest.mock import patch

from sentinel.capture import build_flow_features
from sentinel.detector import detect


class DetectionPhaseOneTests(unittest.TestCase):
    def test_single_packet_does_not_create_infinite_or_artificial_rate(self):
        flow = {
            "start": 100.0,
            "last": 100.0,
            "packets": 1,
            "bytes": 64,
            "syn": 1,
        }
        features = build_flow_features(flow, unique_dst_ports=1)
        self.assertEqual(features["packets_per_second"], 0.0)
        self.assertEqual(features["bytes_per_second"], 0.0)
        self.assertEqual(features["duration"], 0.0)

    def test_single_packet_does_not_trigger_flooding_rule(self):
        features = {
            "duration": 0.0,
            "packet_count": 1,
            "byte_count": 64,
            "mean_packet_size": 64.0,
            "syn_count": 1,
            "unique_dst_ports": 1,
            "packets_per_second": 0.0,
            "bytes_per_second": 0.0,
        }
        with patch("sentinel.detector.score_flow", return_value=(0.1, False)):
            row = detect(features, "192.0.2.1", "198.51.100.1", "TCP", 443)
        self.assertNotIn("flooding", row["rule_alerts"].lower())

    def test_port_scan_rule_uses_cross_flow_port_count(self):
        features = {
            "duration": 5.0,
            "packet_count": 15,
            "byte_count": 900,
            "mean_packet_size": 60.0,
            "syn_count": 15,
            "unique_dst_ports": 12,
            "packets_per_second": 3.0,
            "bytes_per_second": 180.0,
        }
        with patch("sentinel.detector.score_flow", return_value=(0.1, False)):
            row = detect(features, "192.0.2.1", "198.51.100.1", "TCP", 22)
        self.assertIn("port-scan", row["rule_alerts"].lower())


if __name__ == "__main__":
    unittest.main()
