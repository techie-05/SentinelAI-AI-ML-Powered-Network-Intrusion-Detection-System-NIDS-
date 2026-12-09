import unittest
from sentinel.live_features import BidirectionalFlowTable, LIVE_FEATURES, canonical_flow_key

class LiveFeatureTests(unittest.TestCase):
    def test_forward_and_reverse_packets_share_flow(self):
        table = BidirectionalFlowTable(inactivity_timeout=2)
        table.add_packet("10.0.0.1", 50000, "10.0.0.2", 443,
                         "TCP", 100, 1.0, tcp_flags=0x02)
        table.add_packet("10.0.0.2", 443, "10.0.0.1", 50000,
                         "TCP", 80, 1.1, tcp_flags=0x12)
        self.assertEqual(len(table.flows), 1)
        flow = next(iter(table.flows.values()))
        row = flow.to_features()
        self.assertEqual(row["Total Fwd Packets"], 1)
        self.assertEqual(row["Total Backward Packets"], 1)
        self.assertEqual(row["Total Length of Fwd Packets"], 100)
        self.assertEqual(row["Total Length of Bwd Packets"], 80)

    def test_duration_is_microseconds_and_rates_are_per_second(self):
        table = BidirectionalFlowTable()
        table.add_packet("a", 1, "b", 2, "TCP", 100, 10.0, 0x02)
        table.add_packet("a", 1, "b", 2, "TCP", 100, 10.5, 0x10)
        row = next(iter(table.flows.values())).to_features()
        self.assertAlmostEqual(row["Flow Duration"], 500000.0)
        self.assertAlmostEqual(row["Flow Bytes/s"], 400.0)
        self.assertAlmostEqual(row["Flow Packets/s"], 4.0)

    def test_tcp_flags_are_counted(self):
        table = BidirectionalFlowTable()
        table.add_packet("a", 1, "b", 2, "TCP", 60, 1.0, 0x3F)
        row = next(iter(table.flows.values())).to_features()
        for name in ["SYN Flag Count", "ACK Flag Count", "FIN Flag Count",
                     "RST Flag Count", "PSH Flag Count", "URG Flag Count"]:
            self.assertEqual(row[name], 1.0)

    def test_feature_count_and_order(self):
        self.assertEqual(len(LIVE_FEATURES), 20)
        self.assertEqual(len(set(LIVE_FEATURES)), 20)

    def test_expired_flow_flush(self):
        table = BidirectionalFlowTable(inactivity_timeout=2)
        table.add_packet("a", 1, "b", 2, "UDP", 50, 1.0)
        self.assertEqual(len(table.pop_expired(2.0)), 0)
        self.assertEqual(len(table.pop_expired(4.0)), 1)

if __name__ == "__main__":
    unittest.main()
