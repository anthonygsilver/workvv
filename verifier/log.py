"""Local SQLite session log (for later confidence calibration and the handwriting corpus).

Logged: the confirmed problem, per-line features and verdicts, user corrections, the final
result. Never logged: anything from the reference (only a milestone-hit *count* per line).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, started REAL, domain TEXT, statement TEXT, givens TEXT, target TEXT,
  trust TEXT, ended REAL, final TEXT);
CREATE TABLE IF NOT EXISTS lines(
  session_id TEXT, ts REAL, line_id TEXT, display_no INTEGER, latex TEXT, source TEXT,
  transcription_conf REAL, verdict TEXT, via_ecf INTEGER, slip TEXT, k INTEGER, units TEXT,
  unphysical TEXT, milestones_hit INTEGER, answer TEXT, confidence REAL, completion REAL);
CREATE TABLE IF NOT EXISTS corrections(
  session_id TEXT, ts REAL, line_id TEXT, before_latex TEXT, after_latex TEXT, crop_path TEXT);
"""


def default_db_path() -> Path:
    base = os.environ.get("WV_DATA_DIR") or os.path.join(os.environ.get("LOCALAPPDATA", str(Path.home())), "WorkVerifier")
    return Path(base) / "sessions.db"


class SessionLog:
    def __init__(self, session, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        self.id = uuid.uuid4().hex
        self.session = session
        self._sig: dict = {}
        p = session.problem
        trust = session._reference.trust if session._reference is not None else None
        self.db.execute("INSERT INTO sessions(id, started, domain, statement, givens, target, trust) VALUES (?,?,?,?,?,?,?)",
                        (self.id, time.time(), p.domain, p.statement,
                         json.dumps([g.__dict__ for g in p.givens], default=str), p.target, trust))
        self.db.commit()

    def update(self) -> None:
        """Write rows for lines whose outcome changed since the last call."""
        ro = self.session.readout()
        now = time.time()
        rows = []
        for r in self.session.results:
            sig = (r.line.latex, r.line.source, r.verdict, r.slip, r.k, str(r.units), str(r.unphysical),
                   len(r.milestones), r.answer, r.repaired)
            if self._sig.get(r.line.id) == sig:
                continue
            self._sig[r.line.id] = sig
            rows.append((self.id, now, r.line.id, r.no, r.line.latex, r.line.source, r.line.confidence,
                         r.verdict + ("/repaired" if r.repaired else ""), int(r.via_ecf), r.slip, r.k,
                         json.dumps([str(d) for d in r.units]) if r.units else None,
                         json.dumps(r.unphysical) if r.unphysical else None,
                         len(r.milestones), r.answer, ro.confidence, ro.completion))
        if rows:
            self.db.executemany("INSERT INTO lines VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self.db.commit()

    def correction(self, line_id: str, before: str, after: str, crop_path: str | None = None) -> None:
        self.db.execute("INSERT INTO corrections VALUES (?,?,?,?,?,?)", (self.id, time.time(), line_id, before, after, crop_path))
        self.db.commit()

    def close(self) -> None:
        final = next((r.answer for r in reversed(self.session.results) if r.answer), None)
        self.db.execute("UPDATE sessions SET ended=?, final=? WHERE id=?", (time.time(), final, self.id))
        self.db.commit()
        self.db.close()
