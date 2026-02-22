from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import Settings


class LoggingService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path: Path = settings.sqlite_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_ts TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prediction_seconds REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    distance_km REAL NOT NULL,
                    hour INTEGER NOT NULL,
                    drift_warning INTEGER NOT NULL,
                    drift_reasons TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prediction_logs_event_ts ON prediction_logs(event_ts)")
            conn.commit()

    def log_prediction(
        self,
        *,
        event_ts: datetime,
        model_version: str,
        prediction: float,
        latency_ms: float,
        distance_km: float,
        hour: int,
        drift_warning: bool,
        drift_reasons: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs (
                    event_ts, model_version, prediction_seconds, latency_ms, distance_km, hour, drift_warning, drift_reasons
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_ts.isoformat(),
                    model_version,
                    float(prediction),
                    float(latency_ms),
                    float(distance_km),
                    int(hour),
                    1 if drift_warning else 0,
                    drift_reasons or "",
                ),
            )
            conn.commit()

    def get_aggregates(self) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM prediction_logs")
            total = int(cur.fetchone()[0])
            cur.execute("SELECT AVG(latency_ms), AVG(prediction_seconds) FROM prediction_logs")
            row = cur.fetchone()
            avg_latency = float(row[0]) if row and row[0] is not None else None
            avg_pred = float(row[1]) if row and row[1] is not None else None
            cur.execute(
                """
                SELECT model_version, COUNT(*) as c
                FROM prediction_logs
                GROUP BY model_version
                ORDER BY c DESC
                LIMIT 5
                """
            )
            by_model = [{"model_version": r[0], "count": int(r[1])} for r in cur.fetchall()]
            cur.execute(
                """
                SELECT drift_warning, COUNT(*) as c
                FROM prediction_logs
                GROUP BY drift_warning
                """
            )
            drift_counts = {("warning" if r[0] == 1 else "ok"): int(r[1]) for r in cur.fetchall()}

        return {
            "total": total,
            "avg_latency_ms": avg_latency,
            "avg_predicted_seconds": avg_pred,
            "by_model_top5": by_model,
            "drift_counts": drift_counts,
        }

