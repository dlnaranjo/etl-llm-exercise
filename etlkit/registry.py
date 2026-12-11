"""Registro de corridas en SQLite.

Un gestor de procesos no solo ejecuta: también deja rastro. Cada corrida de un
job queda guardada con su estado, duración, filas de salida, errores, métricas y
un *snapshot* del esquema. Eso habilita dos cosas: auditar el historial y
comparar el esquema de hoy contra la última corrida buena (detección de drift).
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from typing import Any, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    job         TEXT NOT NULL,
    status      TEXT NOT NULL,
    started_at  REAL,
    finished_at REAL,
    rows_out    INTEGER,
    error       TEXT,
    metrics     TEXT,
    schema_json TEXT
);
"""


@dataclass
class RunRecord:
    run_id: str
    job: str
    status: str
    started_at: Optional[float]
    finished_at: Optional[float]
    rows_out: Optional[int]
    error: Optional[str]
    schema_json: Optional[str]

    @property
    def duration(self) -> Optional[float]:
        if self.started_at is None or self.finished_at is None:
            return None
        return self.finished_at - self.started_at


class RunRegistry:
    def __init__(self, path: str) -> None:
        self.path = path
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def start_run(self, job: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO runs(run_id, job, status, started_at) VALUES (?, ?, ?, ?)",
                (run_id, job, "running", time.time()),
            )
            conn.commit()
        return run_id

    def finish_run(
        self,
        run_id: str,
        status: str,
        *,
        rows_out: Optional[int] = None,
        error: Optional[str] = None,
        metrics: Optional[dict] = None,
        schema_json: Optional[str] = None,
    ) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """UPDATE runs
                   SET status=?, finished_at=?, rows_out=?, error=?, metrics=?, schema_json=?
                   WHERE run_id=?""",
                (status, time.time(), rows_out, error,
                 json.dumps(metrics or {}), schema_json, run_id),
            )
            conn.commit()

    def previous_success(self, job: str, exclude_run_id: str) -> Optional[RunRecord]:
        """La última corrida exitosa de ``job`` distinta de la actual."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                """SELECT * FROM runs
                   WHERE job=? AND status='success' AND run_id!=?
                   ORDER BY finished_at DESC LIMIT 1""",
                (job, exclude_run_id),
            ).fetchone()
        return _to_record(row) if row else None

    def history(self, job: Optional[str] = None, limit: int = 50) -> List[RunRecord]:
        with closing(self._connect()) as conn:
            if job:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE job=? ORDER BY started_at DESC LIMIT ?",
                    (job, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [_to_record(r) for r in rows]


def _to_record(row: Any) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"], job=row["job"], status=row["status"],
        started_at=row["started_at"], finished_at=row["finished_at"],
        rows_out=row["rows_out"], error=row["error"], schema_json=row["schema_json"],
    )
