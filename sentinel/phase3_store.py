"""Separate SQLite storage for experimental Phase 3 predictions."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


class Phase3Store:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(str(self.db_path), timeout=10)

    def _initialize(self):
        # sqlite3's connection context manager commits/rolls back but does
        # not close the connection. closing() guarantees release on Windows.
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS phase3_predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL,
                        src_ip TEXT NOT NULL,
                        src_port INTEGER NOT NULL,
                        dst_ip TEXT NOT NULL,
                        dst_port INTEGER NOT NULL,
                        protocol TEXT NOT NULL,
                        prediction TEXT NOT NULL,
                        prediction_label INTEGER NOT NULL,
                        attack_probability REAL NOT NULL,
                        features_json TEXT NOT NULL
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_phase3_timestamp
                    ON phase3_predictions(timestamp)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_phase3_prediction
                    ON phase3_predictions(prediction)
                """)

    def insert_prediction(self, record: dict[str, Any]):
        features_json = json.dumps(record["features"], allow_nan=False)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("""
                    INSERT INTO phase3_predictions (
                        timestamp, src_ip, src_port, dst_ip, dst_port, protocol,
                        prediction, prediction_label, attack_probability, features_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    float(record["timestamp"]),
                    str(record["src_ip"]), int(record["src_port"]),
                    str(record["dst_ip"]), int(record["dst_port"]),
                    str(record["protocol"]), str(record["prediction"]),
                    int(record["prediction_label"]),
                    float(record["attack_probability"]), features_json
                ))

    def recent_predictions(self, limit: int = 100):
        limit = max(1, min(int(limit), 1000))
        with closing(self._connect()) as conn:
            rows = conn.execute("""
                SELECT timestamp, src_ip, src_port, dst_ip, dst_port, protocol,
                       prediction, prediction_label, attack_probability, features_json
                FROM phase3_predictions
                ORDER BY id DESC LIMIT ?
            """, (limit,)).fetchall()
        keys = [
            "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
            "prediction", "prediction_label", "attack_probability", "features_json"
        ]
        results = []
        for row in rows:
            item = dict(zip(keys, row))
            item["features"] = json.loads(item.pop("features_json"))
            results.append(item)
        return results
