"""Evidence store: SQLite by default (PostgreSQL via the same schema in production).

Every benchmark result, diagnosis and qualification decision is stored with its
evidence tier so the dashboard and reports can never mix synthetic and measured
numbers without saying so.
"""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .models import BenchmarkResult, utcnow

DEFAULT_DB = Path(os.environ.get("GPULAB_DB", Path.cwd() / "results" / "gpulab.sqlite3"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,            -- benchmark | diagnosis | qualification | inventory
    suite TEXT,
    name TEXT,
    status TEXT,
    tier TEXT NOT NULL,
    created TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_run ON records(run_id);
CREATE INDEX IF NOT EXISTS idx_records_kind ON records(kind, created);
"""


class EvidenceStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, run_id: str, kind: str, tier: str, payload: dict[str, Any], suite: str | None = None,
            name: str | None = None, status: str | None = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO records(run_id, kind, suite, name, status, tier, created, payload) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, kind, suite, name, status, tier, utcnow(), json.dumps(payload, default=str)),
            )
            return int(cur.lastrowid or 0)

    def add_result(self, r: BenchmarkResult) -> int:
        return self.add(r.run_id, "benchmark", r.tier.value, r.model_dump(mode="json"), r.suite, r.name, r.status.value)

    def list(self, kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = "SELECT id, run_id, kind, suite, name, status, tier, created FROM records"
        args: tuple[Any, ...] = ()
        if kind:
            q += " WHERE kind = ?"
            args = (kind,)
        q += " ORDER BY id DESC LIMIT ?"
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, (*args, limit))]

    def get(self, record_id: int) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        return d

    def run(self, run_id: str) -> builtins.list[dict[str, Any]]:  # `list` is a method here
        with self._conn() as c:
            rows = c.execute("SELECT * FROM records WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
        return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]
