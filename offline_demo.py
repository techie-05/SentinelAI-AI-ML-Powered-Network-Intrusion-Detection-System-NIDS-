import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime import datetime, timezone
from sentinel.database import init_db, insert_flow, insert_event, clear_data
from sentinel.detector import detect

init_db()
clear_data()
samples = [
    ("192.0.2.10","198.51.100.4","TCP",443, {"duration":3.2,"packet_count":18,"byte_count":9400,"mean_packet_size":522.2,"syn_count":1,"unique_dst_ports":1,"packets_per_second":5.6,"bytes_per_second":2937.5}),
    ("192.0.2.25","198.51.100.9","TCP",22, {"duration":0.8,"packet_count":95,"byte_count":7200,"mean_packet_size":75.8,"syn_count":80,"unique_dst_ports":18,"packets_per_second":118.75,"bytes_per_second":9000}),
    ("192.0.2.30","198.51.100.15","UDP",53, {"duration":4.5,"packet_count":12,"byte_count":780,"mean_packet_size":65,"syn_count":0,"unique_dst_ports":1,"packets_per_second":2.67,"bytes_per_second":173.3})
]
for src,dst,proto,port,features in samples:
    row = detect(features,src,dst,proto,port)
    insert_flow(row)
    if row["verdict"] == "SUSPICIOUS":
        insert_event(row["timestamp"],"DEMO_SECURITY_EVENT",row["severity"],src,row["rule_alerts"])
print("Inserted 3 illustrative offline flows. These are simulated examples, not captured attacks.")
