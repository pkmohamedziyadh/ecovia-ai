"""SQLite data-access layer for ECOVIA AI.

Every function opens a short-lived connection, so the module is safe to use
from Streamlit's re-running scripts. All queries are parameterised.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import config

_initialised: set[str] = set()

COLUMNS = (
    "created_at", "description", "cleaned_text", "predicted_category", "final_category",
    "confidence", "decision_status", "hazard_level", "safety_flags", "recyclable",
    "disposal_action", "explanation", "activity_log",
)


def _path(db_path: Path | str | None) -> Path:
    return Path(db_path) if db_path else Path(config.DB_PATH)


@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = _path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _initialised.discard(str(path))  # file was removed: recreate the schema
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        if str(path) not in _initialised:
            conn.executescript(config.SCHEMA_PATH.read_text())
            _initialised.add(str(path))
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    _initialised.discard(str(_path(db_path)))
    with connect(db_path):
        pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("safety_flags", "activity_log"):
        try:
            d[key] = json.loads(d.get(key) or "[]")
        except (TypeError, json.JSONDecodeError):
            d[key] = []
    return d


# ---------------------------------------------------------------- writes
def insert_classification(record: dict[str, Any], db_path: Path | str | None = None) -> int:
    values = dict(record)
    values.setdefault("created_at", now_iso())
    for key in ("safety_flags", "activity_log"):
        if not isinstance(values.get(key), str):
            values[key] = json.dumps(values.get(key) or [])
    if isinstance(values.get("recyclable"), bool):
        values["recyclable"] = int(values["recyclable"])
    if not values.get("description") or not values.get("decision_status"):
        raise ValueError("description and decision_status are required")
    cols = [c for c in COLUMNS if c in values]
    sql = (f"INSERT INTO classifications ({', '.join(cols)}) "
           f"VALUES ({', '.join('?' for _ in cols)})")
    with connect(db_path) as conn:
        cur = conn.execute(sql, [values[c] for c in cols])
        return int(cur.lastrowid)


def record_feedback(record_id: int, is_correct: bool, corrected_category: str | None = None,
                    note: str | None = None, db_path: Path | str | None = None) -> bool:
    if corrected_category is not None and corrected_category not in config.CATEGORIES:
        raise ValueError(f"Unknown category: {corrected_category}")
    if not is_correct and corrected_category is None and not note:
        raise ValueError("An incorrect rating needs a corrected category or a note")
    with connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE classifications SET feedback = ?, corrected_category = ?, feedback_note = ?, "
            "feedback_at = ? WHERE id = ?",
            ("correct" if is_correct else "incorrect",
             None if is_correct else corrected_category, note, now_iso(), record_id),
        )
        return cur.rowcount == 1


def update_activity_log(record_id: int, log: list[dict], db_path: Path | str | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE classifications SET activity_log = ? WHERE id = ?", (json.dumps(log), record_id))


def delete_classification(record_id: int, db_path: Path | str | None = None) -> bool:
    with connect(db_path) as conn:
        return conn.execute("DELETE FROM classifications WHERE id = ?", (record_id,)).rowcount == 1


def delete_all(db_path: Path | str | None = None) -> int:
    with connect(db_path) as conn:
        return conn.execute("DELETE FROM classifications").rowcount


# ---------------------------------------------------------------- reads
def get_classification(record_id: int, db_path: Path | str | None = None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM classifications WHERE id = ?", (record_id,)).fetchone()
        return _row_to_dict(row) if row else None


def list_classifications(search: str | None = None, categories: list[str] | None = None,
                         statuses: list[str] | None = None, limit: int | None = None,
                         db_path: Path | str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM classifications WHERE 1 = 1"
    params: list[Any] = []
    if search:
        sql += " AND (description LIKE ? ESCAPE '\\' OR disposal_action LIKE ? ESCAPE '\\')"
        term = "%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params += [term, term]
    if categories:
        real = [c for c in categories if c != "unresolved"]
        clauses = []
        if real:
            clauses.append(f"final_category IN ({', '.join('?' for _ in real)})")
            params += real
        if "unresolved" in categories:
            clauses.append("final_category IS NULL")
        sql += " AND (" + " OR ".join(clauses) + ")"
    if statuses:
        sql += f" AND decision_status IN ({', '.join('?' for _ in statuses)})"
        params += statuses
    sql += " ORDER BY created_at DESC, id DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    with connect(db_path) as conn:
        return [_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]


def find_correction(cleaned_text: str, db_path: Path | str | None = None) -> dict | None:
    """Most recent user correction for exactly this cleaned description."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM classifications WHERE cleaned_text = ? AND feedback = 'incorrect' "
            "AND corrected_category IS NOT NULL ORDER BY feedback_at DESC, id DESC LIMIT 1",
            (cleaned_text,),
        ).fetchone()
        return _row_to_dict(row) if row else None


def get_corrections(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, description, corrected_category FROM classifications "
            "WHERE feedback = 'incorrect' AND corrected_category IS NOT NULL"
        ).fetchall()
        return [dict(r) for r in rows]


def count(db_path: Path | str | None = None) -> int:
    with connect(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM classifications").fetchone()[0])
