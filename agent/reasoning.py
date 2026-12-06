"""REASON and DECIDE: turn a raw ML prediction into a justified decision.

Evidence combined here:
  * model confidence (top probability) and margin over the runner-up
  * vocabulary coverage (does the model recognise any word at all?)
  * explicit material words the user typed (consistency check)
  * materials outside the supported categories (honest "not supported")
  * remembered user corrections for the exact same description
  * rule-based safety flags (hazards override normal advice)

Decision statuses
  confident   - high confidence, consistent evidence
  uncertain   - plausible answer, shown with a caution and the alternative
  clarify     - not enough evidence: the agent asks a question instead of guessing
  hazard      - a critical safety rule fired; safety advice takes priority
  unsupported - the item is made of a material the agent does not classify yet
  invalid     - the input could not be used
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import config
from agent import safety
from agent.classifier import ClassificationResult
from agent.perception import Percept

OUT_OF_SCOPE_PATH = config.BASE_DIR / "knowledge" / "out_of_scope.json"
WEAK_ORGANIC_CUES = {"food", "leftover", "leftovers", "scraps"}


@dataclass
class Decision:
    status: str
    category: str | None
    confidence: float
    reasons: list[str] = field(default_factory=list)
    clarification_questions: list[str] = field(default_factory=list)
    safety_flags: list[safety.SafetyFlag] = field(default_factory=list)
    hazard_level: str = "none"
    source: str = "model"            # model | memory | user_material | rules
    alternative: tuple[str, float] | None = None
    unsupported_material: dict | None = None


@lru_cache(maxsize=1)
def load_out_of_scope() -> dict:
    return json.loads(Path(OUT_OF_SCOPE_PATH).read_text())["materials"]


def detect_out_of_scope(cleaned_text: str) -> dict | None:
    for key, spec in load_out_of_scope().items():
        hits = safety._matches(cleaned_text, spec["keywords"])
        if hits:
            return {"id": key, "label": spec["label"], "advice": spec["advice"], "matched": hits}
    return None


def label(cat: str | None) -> str:
    return config.CATEGORIES.get(cat, {}).get("label", "Unknown") if cat else "Unresolved"


class ReasoningEngine:
    def __init__(self, high: float = config.HIGH_CONFIDENCE, low: float = config.LOW_CONFIDENCE,
                 min_margin: float = config.MIN_MARGIN, min_known: int = config.MIN_KNOWN_TERMS):
        self.high, self.low, self.min_margin, self.min_known = high, low, min_margin, min_known

    def decide(self, percept: Percept, result: ClassificationResult | None,
               remembered: dict | None = None) -> Decision:
        if not percept.is_valid or result is None:
            return Decision(status="invalid", category=None, confidence=0.0,
                            reasons=percept.issues or ["The input could not be analysed."],
                            clarification_questions=["Please describe the item, e.g. 'empty glass jam jar'."])

        reasons: list[str] = []
        top, conf = result.category, result.confidence
        alt = result.runner_up
        status, category, source = "", top, "model"

        # --- 1. memory: an earlier user correction for the same description
        if remembered and remembered.get("corrected_category") in config.CATEGORIES:
            category = remembered["corrected_category"]
            source = "memory"
            status = "confident"
            reasons.append(
                f"You previously corrected this exact description to {label(category)} "
                f"(record #{remembered['id']}); the agent applies your correction instead of the "
                f"model's prediction ({label(top)}, {conf:.0%}).")

        strong_cues = {c: w for c, w in percept.material_cues.items()
                       if not (c == "organic" and set(w) <= WEAK_ORGANIC_CUES)}
        out_of_scope = detect_out_of_scope(percept.cleaned_text)

        if not status:
            # --- 2. materials the agent does not support yet
            if out_of_scope and not strong_cues:
                flags = safety.assess(percept.cleaned_text, None)
                crit = safety.critical_flags(flags)
                reasons.append(
                    f"The description mentions {out_of_scope['label'].lower()} "
                    f"({', '.join(out_of_scope['matched'])}), which is outside the five categories "
                    "this agent classifies. It reports this instead of forcing a wrong category.")
                return Decision(status="hazard" if crit else "unsupported", category=None,
                                confidence=conf, reasons=reasons, safety_flags=flags,
                                hazard_level=safety.hazard_level(flags), source="rules",
                                unsupported_material=out_of_scope)

            # --- 3. vocabulary coverage
            if len(result.known_terms) < self.min_known:
                status, category = "clarify", None
                unknown = ", ".join(f"'{t}'" for t in result.unknown_terms[:4]) or "the words used"
                reasons.append(f"None of the words ({unknown}) appear in the training vocabulary, "
                               "so any prediction would be a guess.")
            # --- 4. confidence and margin
            elif conf >= self.high and result.margin >= self.min_margin:
                status = "confident"
                reasons.append(f"The model is {conf:.0%} confident in {label(top)}, "
                               f"{result.margin:.0%} ahead of {label(alt[0])}.")
            elif conf < self.low:
                status, category = "clarify", None
                reasons.append(f"The highest probability is only {conf:.0%} ({label(top)}), "
                               f"below the {self.low:.0%} threshold for making a recommendation.")
            else:
                status = "uncertain"
                why = (f"below the {self.high:.0%} confidence threshold" if conf < self.high
                       else f"only {result.margin:.0%} ahead of {label(alt[0])}")
                reasons.append(f"{label(top)} is the most likely category ({conf:.0%}) but {why}.")

            # --- 5. consistency with materials the user named explicitly
            if len(strong_cues) == 1:
                stated = next(iter(strong_cues))
                words = ", ".join(strong_cues[stated])
                if stated == top:
                    reasons.append(f"Consistent with the material you mentioned ('{words}').")
                elif result.probabilities.get(stated, 0) >= 0.10 or status == "clarify":
                    category, source = stated, "user_material"
                    status = "uncertain"
                    reasons.append(
                        f"You explicitly mentioned '{words}', which indicates {label(stated)}. The model "
                        f"leaned towards {label(top)} ({conf:.0%}), so the agent follows the stated "
                        "material but marks the result as uncertain.")
                else:
                    if status == "confident":
                        status = "uncertain"
                    reasons.append(f"Note: you mentioned '{words}' ({label(stated)}) but the model "
                                   f"strongly predicts {label(top)}.")
            elif len(strong_cues) > 1:
                mats = " and ".join(label(c) for c in strong_cues)
                reasons.append(f"The description names several materials ({mats}); the item may be a "
                               "composite. Separate the parts if possible.")
                if status == "confident":
                    status = "uncertain"

        # --- 6. safety rules (evaluated against the reasoned category)
        flags = safety.assess(percept.cleaned_text, category)
        crit = safety.critical_flags(flags)
        if crit:
            if status != "confident" and source == "model":
                category = None
            status = "hazard"
            reasons.append("Safety rule triggered: " + "; ".join(
                f"{f.label} ({', '.join(f.matched)})" for f in crit)
                + ". Special-handling advice overrides normal recycling guidance.")
        elif flags:
            reasons.append("Handling notes: " + "; ".join(f.label for f in flags) + ".")
        if out_of_scope and strong_cues:
            reasons.append(f"Part of the item may be {out_of_scope['label'].lower()} "
                           f"({', '.join(out_of_scope['matched'])}); separate it if you can.")

        questions = self._questions(status, result, percept, category)
        return Decision(status=status, category=category, confidence=conf, reasons=reasons,
                        clarification_questions=questions, safety_flags=flags,
                        hazard_level=safety.hazard_level(flags), source=source,
                        alternative=alt if status in ("uncertain", "clarify") else None,
                        unsupported_material=out_of_scope if strong_cues else None)

    @staticmethod
    def _questions(status: str, result: ClassificationResult, percept: Percept,
                   category: str | None) -> list[str]:
        if status == "clarify":
            q = ["What is the item mainly made of: plastic, paper/cardboard, glass, "
                 "food/plant material or electronics?"]
            if result.confidence >= 0.25:
                q.append(f"Is it closer to {label(result.category).lower()} or "
                         f"{label(result.runner_up[0]).lower()}?")
            q.append("What was it used for (e.g. drink bottle, food packaging, device)?")
            return q
        if status == "uncertain":
            q = []
            if result.runner_up[0] and result.runner_up[0] != category:
                q.append(f"If the item is actually {label(result.runner_up[0]).lower()}, "
                         "please correct the result below.")
            if category in ("paper", "plastic") and not percept.condition_cues:
                q.append("Is the item clean, or soiled with food or grease?")
            return q
        return []
