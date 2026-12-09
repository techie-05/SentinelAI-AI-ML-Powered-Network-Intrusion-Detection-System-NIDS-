"""Experimental Phase 3 bidirectional CICIDS-feature capture pipeline.

This remains separate from sentinel/capture.py and the Phase 1 detector.
It is an experimental candidate integration path, not a production-approved NIDS.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

from .live_features import BidirectionalFlowTable, LIVE_FEATURES
from .live_model import LiveCICIDSModel
from .phase3_store import Phase3Store


class Phase3LiveCapture:
    def __init__(
        self,
        interface: Optional[str] = None,
        inactivity_timeout: float = 10.0,
        db_path: Path | str = "data/phase3_live.db",
        model: Optional[LiveCICIDSModel] = None,
        store: Optional[Phase3Store] = None,
        flush_interval: float = 0.5,
    ):
        self.interface = interface
        self.inactivity_timeout = float(inactivity_timeout)
        self.flush_interval = float(flush_interval)
        if self.inactivity_timeout <= 0:
            raise ValueError("inactivity_timeout must be positive")
        if self.flush_interval <= 0:
            raise ValueError("flush_interval must be positive")

        self.model = model or LiveCICIDSModel()
        self.store = store or Phase3Store(db_path)
        self.table = BidirectionalFlowTable(self.inactivity_timeout)
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None
        self.packet_total = 0
        self.prediction_total = 0
        self._lock = threading.Lock()
        self._sniffer = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.error = None
        self.packet_total = 0
        self.prediction_total = 0
        self.thread = threading.Thread(
            target=self._run, name="Phase3LiveCapture", daemon=True
        )
        self.thread.start()

    def stop(self, join_timeout: float = 20.0):
        """Request shutdown and wait a bounded time for capture and final flush."""
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=join_timeout)
        if self.thread and self.thread.is_alive():
            raise TimeoutError(
                "Phase 3 worker is still running after "
                f"{join_timeout:.1f}s. Check capture/model/database performance."
            )
        if self.error:
            raise RuntimeError(f"Phase 3 capture failed: {self.error}")

    def _run(self):
        sniffer = None
        try:
            from scapy.all import AsyncSniffer

            sniffer = AsyncSniffer(
                iface=self.interface,
                prn=self._packet,
                store=False,
            )
            self._sniffer = sniffer
            sniffer.start()

            # Expire idle flows while capture is active.
            while not self.stop_event.wait(self.flush_interval):
                self._flush_expired()

            # Stop Scapy's own thread. AsyncSniffer exposes `running`, not
            # Thread.is_alive(); join() waits for its internal worker thread.
            if sniffer.running:
                sniffer.stop(join=False)
            sniffer.join(timeout=5.0)
            if sniffer.running:
                raise TimeoutError(
                    "Scapy AsyncSniffer is still running after 5 seconds."
                )

            sniff_error = getattr(sniffer, "exception", None)
            if sniff_error is not None:
                raise RuntimeError(f"Scapy capture error: {sniff_error}")

            # No more packets can arrive after the sniffer has stopped.
            self._flush_expired(force=True)

        except Exception as exc:
            self.error = str(exc)
            if sniffer is not None:
                try:
                    if sniffer.running:
                        sniffer.stop(join=False)
                    sniffer.join(timeout=2.0)
                except Exception:
                    pass

    def _packet(self, packet):
        from scapy.all import IP, TCP, UDP

        if IP not in packet:
            return
        ip = packet[IP]
        if TCP in packet:
            transport = packet[TCP]
            protocol = "TCP"
            src_port, dst_port = int(transport.sport), int(transport.dport)
            tcp_flags = int(transport.flags)
        elif UDP in packet:
            transport = packet[UDP]
            protocol = "UDP"
            src_port, dst_port = int(transport.sport), int(transport.dport)
            tcp_flags = 0
        else:
            return

        packet_length = int(ip.len) if ip.len is not None else len(ip)
        timestamp = float(packet.time)

        with self._lock:
            self.table.add_packet(
                src_ip=str(ip.src),
                src_port=src_port,
                dst_ip=str(ip.dst),
                dst_port=dst_port,
                protocol=protocol,
                packet_length=packet_length,
                timestamp=timestamp,
                tcp_flags=tcp_flags,
            )
            self.packet_total += 1

    def _flush_expired(self, force: bool = False):
        with self._lock:
            expired = self.table.pop_expired(time.time(), force=force)

        if not expired:
            return

        feature_rows = []
        for flow in expired:
            features = flow.to_features()
            self._validate_features(features)
            feature_rows.append(features)

        predict_many = getattr(self.model, "predict_many", None)
        if callable(predict_many):
            results = predict_many(feature_rows)
        else:
            results = [self.model.predict(row) for row in feature_rows]

        if len(results) != len(expired):
            raise RuntimeError(
                "Model returned a different number of predictions than input flows."
            )

        for flow, features, result in zip(expired, feature_rows, results):
            record = {
                "timestamp": float(flow.last_seen),
                "src_ip": flow.src_ip,
                "src_port": flow.src_port,
                "dst_ip": flow.dst_ip,
                "dst_port": flow.dst_port,
                "protocol": flow.protocol,
                **result,
                "features": features,
            }
            self.store.insert_prediction(record)
            self.prediction_total += 1

    @staticmethod
    def _validate_features(features: dict):
        missing = [name for name in LIVE_FEATURES if name not in features]
        if missing:
            raise ValueError(f"Missing Phase 3 features: {missing}")
        for name in LIVE_FEATURES:
            value = float(features[name])
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"Non-finite Phase 3 feature: {name}")
