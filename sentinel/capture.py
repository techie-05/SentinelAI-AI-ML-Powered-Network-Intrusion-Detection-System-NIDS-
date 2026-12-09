import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

from .detector import detect
from .database import insert_flow, insert_event


def build_flow_features(flow, unique_dst_ports):
    """Convert one directional flow accumulator into model/detector features.

    A one-packet flow has no measurable inter-packet duration. We report zero
    rates rather than inventing a 1 ms duration that would imply 1,000 pps.
    For multi-packet flows, rates use the observed first-to-last packet span.
    """
    count = int(flow["packets"])
    size = int(flow["bytes"])
    duration = max(float(flow["last"] - flow["start"]), 0.0)

    if count < 2:
        pps = 0.0
        bps = 0.0
    else:
        rate_duration = max(duration, 0.05)
        pps = count / rate_duration
        bps = size / rate_duration

    return {
        "duration": duration,
        "packet_count": count,
        "byte_count": size,
        "mean_packet_size": size / count if count else 0.0,
        "syn_count": int(flow["syn"]),
        "unique_dst_ports": int(unique_dst_ports),
        "packets_per_second": pps,
        "bytes_per_second": bps,
    }


class LiveCapture:
    def __init__(self, interface=None, window_seconds=10):
        self.interface = interface
        self.window_seconds = window_seconds
        self.stop_event = threading.Event()
        self.thread = None
        self.flows = {}
        self.lock = threading.Lock()
        self.packet_total = 0
        self.error = None
        # Tracks destination-port diversity per source/destination pair over
        # a rolling 60-second window. This cannot be derived from one flow key.
        self.port_activity = defaultdict(dict)
        self.port_window_seconds = 60

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)

    def _run(self):
        try:
            from scapy.all import sniff
            while not self.stop_event.is_set():
                sniff(
                    iface=self.interface,
                    prn=self._packet,
                    store=False,
                    timeout=1,
                    stop_filter=lambda _: self.stop_event.is_set(),
                )
                self._flush_expired()
            # Do not silently lose flows that have not reached the inactivity
            # timeout when the operator presses Stop.
            self._flush_expired(force=True)
        except Exception as exc:
            self.error = str(exc)
            insert_event(
                datetime.now(timezone.utc).isoformat(),
                "CAPTURE_ERROR",
                "HIGH",
                "-",
                self.error,
            )

    def _packet(self, packet):
        from scapy.all import IP, TCP, UDP
        if IP not in packet:
            return

        ip = packet[IP]
        if TCP in packet:
            proto = "TCP"
            dport = int(packet[TCP].dport)
            flags = int(packet[TCP].flags)
            # Count initial SYNs, excluding SYN-ACK responses.
            syn = int(bool(flags & 0x02) and not bool(flags & 0x10))
        elif UDP in packet:
            proto = "UDP"
            dport = int(packet[UDP].dport)
            syn = 0
        else:
            proto = str(ip.proto)
            dport = 0
            syn = 0

        key = (ip.src, ip.dst, proto, dport)
        source_destination = (ip.src, ip.dst)
        now = time.time()

        with self.lock:
            flow = self.flows.setdefault(
                key,
                {
                    "start": now,
                    "last": now,
                    "packets": 0,
                    "bytes": 0,
                    "syn": 0,
                },
            )
            flow["last"] = now
            flow["packets"] += 1
            flow["bytes"] += len(packet)
            flow["syn"] += syn

            ports = self.port_activity[source_destination]
            ports[dport] = now
            self.packet_total += 1

    def _get_unique_port_count(self, src, dst, now):
        ports = self.port_activity.get((src, dst), {})
        cutoff = now - self.port_window_seconds
        for port, seen_at in list(ports.items()):
            if seen_at < cutoff:
                del ports[port]
        if not ports:
            self.port_activity.pop((src, dst), None)
            return 0
        return len(ports)

    def _flush_expired(self, force=False):
        now = time.time()
        ready = []

        with self.lock:
            for key, flow in list(self.flows.items()):
                if force or now - flow["last"] >= self.window_seconds:
                    src, dst, proto, port = key
                    unique_ports = self._get_unique_port_count(src, dst, now)
                    ready.append((key, flow.copy(), unique_ports))
                    del self.flows[key]

        for (src, dst, proto, port), flow, unique_ports in ready:
            features = build_flow_features(flow, unique_ports)
            row = detect(features, src, dst, proto, port)
            insert_flow(row)
            if row["verdict"] == "SUSPICIOUS":
                insert_event(
                    row["timestamp"],
                    "NETWORK_ANOMALY",
                    row["severity"],
                    src,
                    row["rule_alerts"],
                )
