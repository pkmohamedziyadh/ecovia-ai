"""End-to-end agent behaviour: the assignment's required test scenarios."""
from __future__ import annotations

import pytest

from agent.agent import CYCLE


@pytest.mark.parametrize("text,category,status", [
    ("Plastic water bottle", "plastic", "confident"),
    ("Newspaper", "paper", "confident"),
    ("Banana peel", "organic", "confident"),
    ("Glass jar", "glass", "confident"),
    ("Old mobile phone", "electronic", "confident"),
    ("Cardboard box", "paper", "confident"),
])
def test_standard_items(agent, text, category, status):
    r = agent.run(text)
    assert r.category == category
    assert r.status == status
    assert r.recommendation.recyclable is True
    assert r.recommendation.disposal_method


def test_food_contaminated_paper_is_not_recycled(agent):
    for text in ("food-contaminated paper", "greasy pizza box"):
        r = agent.run(text)
        assert r.category == "paper"
        assert "contaminated" in [f.id for f in r.decision.safety_flags]
        assert r.recommendation.recyclable is False
        assert "compost" in r.recommendation.disposal_method.lower()


@pytest.mark.parametrize("text,flag", [
    ("used battery", "battery"),
    ("swollen lithium power bank", "battery"),
    ("half empty bottle of bleach", "chemical"),
    ("used syringe needle", "medical"),
    ("broken CFL tube light", "mercury"),
])
def test_hazards_get_special_handling(agent, text, flag):
    r = agent.run(text)
    assert r.status == "hazard"
    assert r.decision.hazard_level == "critical"
    assert flag in [f.id for f in r.decision.safety_flags]
    assert r.recommendation.recyclable is False
    assert r.recommendation.preparation == []  # no generic "rinse and recycle" steps
    assert "recycling bin" not in r.recommendation.disposal_method.lower()


def test_low_confidence_hazard_does_not_guess_category(agent):
    r = agent.run("used syringe")
    assert r.status == "hazard" and r.category is None
    assert "hazardous" in r.recommendation.display_name.lower()


@pytest.mark.parametrize("text", ["xyzzy flurbo", "qwerty asdf zxcv"])
def test_unknown_material_asks_for_clarification(agent, text):
    r = agent.run(text)
    assert r.status == "clarify"
    assert r.category is None
    assert r.decision.clarification_questions
    assert r.recommendation.recyclable is None


def test_ambiguous_description_is_not_confident(agent):
    r = agent.run("some stuff from the kitchen")
    assert r.status in ("clarify", "uncertain")
    assert r.decision.clarification_questions


def test_unsupported_material_is_reported_honestly(agent):
    r = agent.run("empty aluminium soda can")
    assert r.status == "unsupported"
    assert r.category is None
    assert "metal" in r.recommendation.display_name.lower()


def test_broken_glass_gets_safety_advice(agent):
    r = agent.run("broken mirror")
    ids = [f.id for f in r.decision.safety_flags]
    assert r.category == "glass"
    assert "sharp_glass" in ids and "non_container_glass" in ids
    assert r.recommendation.recyclable is False
    assert any("gloves" in p.lower() for p in r.recommendation.precautions)


def test_glass_bottle_has_no_glass_warnings(agent):
    r = agent.run("empty wine bottle")
    assert r.category == "glass" and r.decision.safety_flags == []


def test_invalid_input(agent):
    r = agent.run("   ")
    assert r.status == "invalid" and r.record_id is None


def test_activity_log_follows_the_cycle(agent):
    r = agent.run("plastic bottle")
    assert [e.step for e in r.log] == CYCLE
    assert r.record_id is not None


def test_memory_stores_every_run(agent):
    r = agent.run("banana peel")
    rec = agent.memory.get(r.record_id)
    assert rec["final_category"] == "organic"
    assert rec["decision_status"] == "confident"
    assert len(rec["activity_log"]) == len(CYCLE)
    assert rec["confidence"] == pytest.approx(r.classification.confidence, abs=1e-4)


def test_agent_applies_remembered_correction(agent):
    first = agent.run("tetra brick thing")
    agent.memory.feedback(first.record_id, False, "paper", "it is a juice carton")
    second = agent.run("Tetra brick thing!")  # same cleaned text
    assert second.category == "paper"
    assert second.decision.source == "memory"
    assert any("previously corrected" in r for r in second.decision.reasons)


def test_explanation_mentions_category_and_confidence(agent):
    r = agent.run("glass jar")
    assert "Glass" in r.evaluation.explanation
    assert "%" in r.evaluation.explanation
    assert r.evaluation.confidence_band == "high"


def test_html_in_input_is_stored_verbatim_not_executed(agent):
    r = agent.run("<script>alert(1)</script> plastic bottle")
    rec = agent.memory.get(r.record_id)
    assert rec["description"].startswith("<script>")  # stored as data; UI escapes on output
