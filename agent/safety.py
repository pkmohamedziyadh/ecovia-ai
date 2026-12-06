"""Rule-based safety layer used during REASON.

Hazards (batteries, chemicals, medical waste, mercury, sharp glass, food
contamination...) are detected with explicit, auditable rules loaded from
knowledge/safety_rules.json. They are deliberately independent of the ML model
so that a safety warning never depends on a statistical guess.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import config

SEVERITY_RANK = {"none": 0, "info": 1, "warning": 2, "critical": 3}


@dataclass
class SafetyFlag:
    id: str
    label: str
    severity: str
    matched: list[str]
    recyclable: bool | None
    override_disposal: str | None
    precautions: list[str] = field(default_factory=list)


@lru_cache(maxsize=4)
def load_rules(path: str = str(config.SAFETY_RULES_PATH)) -> list[dict]:
    return json.loads(Path(path).read_text())["rules"]


@lru_cache(maxsize=1024)
def _phrase_pattern(phrase: str) -> re.Pattern:
    words = [re.escape(w) for w in phrase.lower().split()]
    body = r"[\s\-]+".join(words)
    return re.compile(rf"\b{body}(?:s|es)?\b")


def _matches(text: str, phrases: list[str]) -> list[str]:
    return [p for p in phrases if _phrase_pattern(p).search(text)]


def assess(cleaned_text: str, category: str | None) -> list[SafetyFlag]:
    """Return triggered safety flags, most severe first.

    Rules with ``applies_to`` only fire when the (reasoned) category is one of
    those categories, e.g. "greasy" matters for paper, not for organic waste.
    """
    flags: list[SafetyFlag] = []
    for rule in load_rules():
        applies_to = rule.get("applies_to")
        if applies_to and category not in applies_to:
            continue
        matched = _matches(cleaned_text, rule["keywords"])
        if not matched:
            continue
        if rule.get("requires_any") and not _matches(cleaned_text, rule["requires_any"]):
            continue
        flags.append(SafetyFlag(
            id=rule["id"], label=rule["label"], severity=rule["severity"], matched=matched,
            recyclable=rule.get("recyclable"), override_disposal=rule.get("override_disposal"),
            precautions=list(rule.get("precautions", [])),
        ))
    flags.sort(key=lambda f: SEVERITY_RANK[f.severity], reverse=True)
    return flags


def hazard_level(flags: list[SafetyFlag]) -> str:
    return flags[0].severity if flags else "none"


def critical_flags(flags: list[SafetyFlag]) -> list[SafetyFlag]:
    return [f for f in flags if f.severity == "critical"]
