"""REMEMBER: the agent's persistent memory on top of the SQLite layer.

Memory is used in two directions:
  * write - every interaction (input, decision, advice, trace) is stored;
  * read  - before deciding, the agent recalls whether the user has already
            corrected the same description, and applies that correction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

import config
from database import database as db


class AgentMemory:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = db_path
        db.init_db(db_path)

    # --- write ------------------------------------------------------------
    def remember(self, record: dict[str, Any]) -> int:
        return db.insert_classification(record, self.db_path)

    def feedback(self, record_id: int, is_correct: bool, corrected_category: str | None = None,
                 note: str | None = None) -> bool:
        return db.record_feedback(record_id, is_correct, corrected_category, note, self.db_path)

    def update_log(self, record_id: int, log: list[dict]) -> None:
        db.update_activity_log(record_id, log, self.db_path)

    def forget(self, record_id: int) -> bool:
        return db.delete_classification(record_id, self.db_path)

    def forget_all(self) -> int:
        return db.delete_all(self.db_path)

    # --- read -------------------------------------------------------------
    def recall_correction(self, cleaned_text: str) -> dict | None:
        return db.find_correction(cleaned_text, self.db_path)

    def get(self, record_id: int) -> dict | None:
        return db.get_classification(record_id, self.db_path)

    def history(self, search: str | None = None, categories: list[str] | None = None,
                statuses: list[str] | None = None, limit: int | None = None) -> list[dict]:
        return db.list_classifications(search, categories, statuses, limit, self.db_path)

    def history_frame(self) -> pd.DataFrame:
        rows = self.history()
        cols = ["id", "created_at", "description", "final_category", "predicted_category",
                "confidence", "decision_status", "hazard_level", "recyclable", "feedback",
                "corrected_category", "disposal_action"]
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows)[cols]
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
        return df

    def statistics(self) -> dict[str, Any]:
        """Aggregates used by the dashboard and analytics pages."""
        df = self.history_frame()
        total = len(df)
        stats: dict[str, Any] = {
            "total": total,
            "per_category": {c: 0 for c in config.CATEGORIES},
            "unresolved": 0,
            "status_counts": {},
            "hazard_count": 0,
            "recyclable_count": 0,
            "not_recyclable_count": 0,
            "depends_count": 0,
            "avg_confidence": None,
            "feedback_count": 0,
            "confirmed_correct": 0,
            "corrected": 0,
            "user_confirmed_accuracy": None,
        }
        if total == 0:
            return stats
        # effective category = user's correction if present, else the agent's final category
        effective = df["corrected_category"].where(df["corrected_category"].notna(), df["final_category"])
        counts = effective.value_counts()
        for c in config.CATEGORIES:
            stats["per_category"][c] = int(counts.get(c, 0))
        stats["unresolved"] = int(effective.isna().sum())
        stats["status_counts"] = {k: int(v) for k, v in df["decision_status"].value_counts().items()}
        stats["hazard_count"] = int((df["hazard_level"] == "critical").sum())
        stats["recyclable_count"] = int((df["recyclable"] == 1).sum())
        stats["not_recyclable_count"] = int((df["recyclable"] == 0).sum())
        resolved = ~df["decision_status"].isin(["clarify", "invalid", "unsupported"])
        stats["depends_count"] = int((df["recyclable"].isna() & resolved).sum())
        conf = df.loc[df["decision_status"] != "invalid", "confidence"].dropna()
        stats["avg_confidence"] = float(conf.mean()) if len(conf) else None
        fb = df["feedback"].dropna()
        stats["feedback_count"] = int(len(fb))
        stats["confirmed_correct"] = int((fb == "correct").sum())
        stats["corrected"] = int((fb == "incorrect").sum())
        if len(fb):
            stats["user_confirmed_accuracy"] = stats["confirmed_correct"] / len(fb)
        return stats
