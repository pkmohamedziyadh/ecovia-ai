"""SQLite persistence layer and memory statistics."""
from __future__ import annotations

import pytest

from agent.memory import AgentMemory
from database import database as db


def _rec(desc="plastic bottle", cat="plastic", status="confident", **kw):
    base = dict(description=desc, cleaned_text=desc.lower(), predicted_category=cat, final_category=cat,
                confidence=0.9, decision_status=status, hazard_level="none", safety_flags=[],
                recyclable=True, disposal_action="Dry recycling bin", explanation="x", activity_log=[])
    base.update(kw)
    return base


def test_insert_and_get(db_path):
    rid = db.insert_classification(_rec(), db_path)
    row = db.get_classification(rid, db_path)
    assert row["description"] == "plastic bottle"
    assert row["recyclable"] == 1
    assert row["safety_flags"] == [] and row["activity_log"] == []
    assert row["created_at"]


def test_required_fields(db_path):
    with pytest.raises(ValueError):
        db.insert_classification({"description": "", "decision_status": "confident"}, db_path)


def test_search_and_filters(db_path):
    db.insert_classification(_rec("plastic bottle"), db_path)
    db.insert_classification(_rec("banana peel", "organic"), db_path)
    db.insert_classification(_rec("100% mystery_item", None, "clarify", final_category=None), db_path)
    assert len(db.list_classifications(db_path=db_path)) == 3
    assert [r["description"] for r in db.list_classifications(search="banana", db_path=db_path)] == ["banana peel"]
    # LIKE wildcards in user search must be treated literally
    assert len(db.list_classifications(search="%", db_path=db_path)) == 1
    assert len(db.list_classifications(search="_", db_path=db_path)) == 1
    assert len(db.list_classifications(categories=["organic"], db_path=db_path)) == 1
    assert len(db.list_classifications(categories=["unresolved"], db_path=db_path)) == 1
    assert len(db.list_classifications(categories=["organic", "unresolved"], db_path=db_path)) == 2
    assert len(db.list_classifications(statuses=["clarify"], db_path=db_path)) == 1
    assert len(db.list_classifications(limit=2, db_path=db_path)) == 2


def test_sql_injection_attempt_is_harmless(db_path):
    db.insert_classification(_rec(), db_path)
    db.list_classifications(search="'; DROP TABLE classifications; --", db_path=db_path)
    assert db.count(db_path) == 1


def test_feedback_and_correction_lookup(db_path):
    rid = db.insert_classification(_rec("juice carton", "plastic"), db_path)
    assert db.record_feedback(rid, False, "paper", "it's a carton", db_path)
    row = db.get_classification(rid, db_path)
    assert row["feedback"] == "incorrect" and row["corrected_category"] == "paper"
    assert db.find_correction("juice carton", db_path)["id"] == rid
    assert db.get_corrections(db_path) == [{"id": rid, "description": "juice carton", "corrected_category": "paper"}]
    with pytest.raises(ValueError):
        db.record_feedback(rid, False, "metal", None, db_path)
    with pytest.raises(ValueError):
        db.record_feedback(rid, False, None, None, db_path)
    assert db.record_feedback(rid, True, db_path=db_path)
    assert db.get_classification(rid, db_path)["corrected_category"] is None


def test_delete(db_path):
    a = db.insert_classification(_rec(), db_path)
    db.insert_classification(_rec(), db_path)
    assert db.delete_classification(a, db_path)
    assert not db.delete_classification(a, db_path)
    assert db.count(db_path) == 1
    assert db.delete_all(db_path) == 1 and db.count(db_path) == 0


def test_database_recreated_if_file_removed(db_path):
    db.insert_classification(_rec(), db_path)
    db_path.unlink()
    db.insert_classification(_rec(), db_path)
    assert db.count(db_path) == 1


def test_statistics(db_path):
    mem = AgentMemory(db_path)
    assert mem.statistics()["total"] == 0
    r1 = mem.remember(_rec("plastic bottle"))
    mem.remember(_rec("battery", "electronic", "hazard", hazard_level="critical", recyclable=False))
    mem.remember(_rec("???", None, "clarify", final_category=None, recyclable=None, confidence=0.3))
    mem.remember(_rec("chicken bones", "organic", recyclable=None))
    mem.feedback(r1, False, "glass")
    s = mem.statistics()
    assert s["total"] == 4
    assert s["per_category"]["glass"] == 1 and s["per_category"]["plastic"] == 0  # correction wins
    assert s["unresolved"] == 1
    assert s["hazard_count"] == 1
    assert (s["recyclable_count"], s["not_recyclable_count"], s["depends_count"]) == (1, 1, 1)
    assert s["feedback_count"] == 1 and s["user_confirmed_accuracy"] == 0.0
    assert s["avg_confidence"] == pytest.approx((0.9 + 0.9 + 0.3 + 0.9) / 4)


def test_feedback_can_be_added_to_training_data(db_path):
    from ml.train_model import load_dataset
    base = len(load_dataset())
    rid = db.insert_classification(_rec("zorbex recycling pod", "plastic"), db_path)
    db.record_feedback(rid, False, "glass", None, db_path)
    df = load_dataset(include_feedback=True, db_path=db_path)
    assert len(df) == base + 1
    row = df[df["item_group"] == f"feedback_{rid}"].iloc[0]
    assert row["category"] == "glass"
