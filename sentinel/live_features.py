"""Bidirectional live-flow feature extraction for SentinelAI.

The feature names/order are selected to match a 20-column CICIDS2017 subset.
Live packet lengths use the IPv4 total length observed by Scapy. Exact parity
with CICFlowMeter must be verified before treating predictions as benchmark-
equivalent: capture filters, flow timeouts, packet-length semantics and
direction conventions can differ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, Any
import math

LIVE_FEATURES = [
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


def _endpoint(ip: str, port: int) -> Tuple[str, int]:
    return str(ip), int(port)


def canonical_flow_key(src_ip: str, src_port: int, dst_ip: str, dst_port: int, protocol: str):
    """Stable bidirectional key; direction is retained by first packet."""
    a = _endpoint(src_ip, src_port)
    b = _endpoint(dst_ip, dst_port)
    return (a, b, str(protocol).upper()) if a <= b else (b, a, str(protocol).upper())


@dataclass
class BidirectionalFlow:
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: str
    first_seen: float
    last_seen: float
    fwd_lengths: list = field(default_factory=list)
    bwd_lengths: list = field(default_factory=list)
    syn_count: int = 0
    ack_count: int = 0
    fin_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    urg_count: int = 0

    def add_packet(self, src_ip: str, src_port: int, dst_ip: str, dst_port: int,
                   packet_length: int, timestamp: float, tcp_flags: int = 0):
        self.last_seen = max(self.last_seen, float(timestamp))
        forward = (
            str(src_ip) == self.src_ip and int(src_port) == self.src_port
            and str(dst_ip) == self.dst_ip and int(dst_port) == self.dst_port
        )
        length = max(0, int(packet_length))
        (self.fwd_lengths if forward else self.bwd_lengths).append(length)

        # TCP flags: FIN=0x01, SYN=0x02, RST=0x04, PSH=0x08,
        # ACK=0x10, URG=0x20. Count flags on every observed packet.
        self.fin_count += int(bool(tcp_flags & 0x01))
        self.syn_count += int(bool(tcp_flags & 0x02))
        self.rst_count += int(bool(tcp_flags & 0x04))
        self.psh_count += int(bool(tcp_flags & 0x08))
        self.ack_count += int(bool(tcp_flags & 0x10))
        self.urg_count += int(bool(tcp_flags & 0x20))

    @staticmethod
    def _stats(values):
        if not values:
            return 0.0, 0.0, 0.0
        return float(max(values)), float(min(values)), float(sum(values) / len(values))

    def to_features(self) -> Dict[str, float]:
        fwd_n, bwd_n = len(self.fwd_lengths), len(self.bwd_lengths)
        fwd_bytes, bwd_bytes = sum(self.fwd_lengths), sum(self.bwd_lengths)
        total_packets = fwd_n + bwd_n
        total_bytes = fwd_bytes + bwd_bytes

        # CICIDS2017 Flow Duration is expressed in microseconds.
        duration_seconds = max(0.0, self.last_seen - self.first_seen)
        duration_microseconds = duration_seconds * 1_000_000.0
        # CICFlowMeter commonly reports zero rates for zero-duration flows.
        flow_bytes_s = total_bytes / duration_seconds if duration_seconds > 0 else 0.0
        flow_packets_s = total_packets / duration_seconds if duration_seconds > 0 else 0.0

        fmax, fmin, fmean = self._stats(self.fwd_lengths)
        bmax, bmin, bmean = self._stats(self.bwd_lengths)

        return {
            "Destination Port": float(self.dst_port),
            "Flow Duration": float(duration_microseconds),
            "Total Fwd Packets": float(fwd_n),
            "Total Backward Packets": float(bwd_n),
            "Total Length of Fwd Packets": float(fwd_bytes),
            "Total Length of Bwd Packets": float(bwd_bytes),
            "Fwd Packet Length Max": fmax,
            "Fwd Packet Length Min": fmin,
            "Fwd Packet Length Mean": fmean,
            "Bwd Packet Length Max": bmax,
            "Bwd Packet Length Min": bmin,
            "Bwd Packet Length Mean": bmean,
            "Flow Bytes/s": float(flow_bytes_s),
            "Flow Packets/s": float(flow_packets_s),
            "SYN Flag Count": float(self.syn_count),
            "ACK Flag Count": float(self.ack_count),
            "FIN Flag Count": float(self.fin_count),
            "RST Flag Count": float(self.rst_count),
            "PSH Flag Count": float(self.psh_count),
            "URG Flag Count": float(self.urg_count),
        }


class BidirectionalFlowTable:
    """Small in-memory flow table; flushes flows after inactivity timeout."""
    def __init__(self, inactivity_timeout: float = 10.0):
        self.inactivity_timeout = float(inactivity_timeout)
        self.flows: Dict[Any, BidirectionalFlow] = {}

    def add_packet(self, src_ip: str, src_port: int, dst_ip: str, dst_port: int,
                   protocol: str, packet_length: int, timestamp: float,
                   tcp_flags: int = 0):
        key = canonical_flow_key(src_ip, src_port, dst_ip, dst_port, protocol)
        flow = self.flows.get(key)
        if flow is None:
            flow = BidirectionalFlow(
                src_ip=str(src_ip), src_port=int(src_port),
                dst_ip=str(dst_ip), dst_port=int(dst_port),
                protocol=str(protocol).upper(),
                first_seen=float(timestamp), last_seen=float(timestamp),
            )
            self.flows[key] = flow
        flow.add_packet(src_ip, src_port, dst_ip, dst_port,
                        packet_length, timestamp, tcp_flags)

    def pop_expired(self, now: float, force: bool = False):
        ready = []
        for key, flow in list(self.flows.items()):
            if force or float(now) - flow.last_seen >= self.inactivity_timeout:
                ready.append(flow)
                del self.flows[key]
        return ready
