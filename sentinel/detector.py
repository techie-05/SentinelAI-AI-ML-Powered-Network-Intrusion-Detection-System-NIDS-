from datetime import datetime, timezone

from .model import score_flow


def detect(features, src_ip, dst_ip, protocol, dst_port):
    score, model_anomaly = score_flow(features)

    alerts = []
    packet_count = int(features.get("packet_count", 0))
    pps = float(features.get("packets_per_second", 0.0))
    syn_count = int(features.get("syn_count", 0))
    unique_ports = int(features.get("unique_dst_ports", 1))

    # Port diversity is tracked across flows for the same source/destination
    # pair by capture.py; it is not inferred from a single flow.
    if unique_ports >= 12:
        alerts.append(
            f"Possible port-scan behaviour: {unique_ports} destination ports "
            "observed for this source/destination pair in the rolling window"
        )

    # Require sufficient packet evidence. A single short packet is not proof
    # of flooding, even if its timestamp span is close to zero.
    if packet_count >= 20 and pps >= 120:
        alerts.append(
            f"High packet rate: {pps:.1f} packets/sec across {packet_count} packets"
        )

    if syn_count >= 35 and packet_count > 40:
        alerts.append(
            f"High initial TCP SYN count: {syn_count} across {packet_count} packets"
        )

    # The bundled Isolation Forest is a synthetic demonstration baseline.
    # Avoid letting tiny flows dominate alerts; this is a conservative
    # evidence gate, not a claim that the model is validated.
    anomaly = bool(model_anomaly and packet_count >= 5)
    if anomaly:
        alerts.append("Experimental ML anomaly: flow differs from demo baseline")

    severity = (
        "CRITICAL" if len(alerts) >= 3
        else "HIGH" if len(alerts) == 2
        else "MEDIUM" if len(alerts) == 1
        else "INFO"
    )
    verdict = "SUSPICIOUS" if alerts else "NORMAL"

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "protocol": protocol,
        "dst_port": int(dst_port or 0),
        **features,
        "anomaly_score": round(float(score), 4),
        "ml_anomaly": int(anomaly),
        "rule_alerts": " | ".join(alerts),
        "severity": severity,
        "verdict": verdict,
    }
