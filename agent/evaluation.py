"""EVALUATE: the agent assesses its own result and explains it."""
from __future__ import annotations

from dataclasses import dataclass, field

import config
from agent.classifier import ClassificationResult
from agent.perception import Percept
from agent.reasoning import Decision, label
from agent.recommendations import Recommendation


@dataclass
class Evaluation:
    confidence_band: str               # high | medium | low | n/a
    explanation: str
    notes: list[str] = field(default_factory=list)
    needs_feedback: bool = False


def confidence_band(conf: float) -> str:
    if conf >= config.HIGH_CONFIDENCE:
        return "high"
    if conf >= config.LOW_CONFIDENCE:
        return "medium"
    return "low"


def evaluate(percept: Percept, result: ClassificationResult | None, decision: Decision,
             rec: Recommendation) -> Evaluation:
    if decision.status == "invalid" or result is None:
        return Evaluation("n/a", " ".join(decision.reasons), needs_feedback=False)

    notes: list[str] = []
    if percept.truncated:
        notes.append("The description was longer than 500 characters and was shortened.")
    if result.unknown_terms:
        notes.append("Words the model has not seen before (ignored by the word features): "
                     + ", ".join(result.unknown_terms[:6]) + ".")
    if decision.source == "memory":
        notes.append("Result taken from your earlier correction (agent memory).")
    if decision.status in ("uncertain", "clarify"):
        notes.append("Low-certainty result: your feedback will help improve future versions.")

    top = result.category
    evidence = ", ".join(f"'{t}'" for t, _ in result.evidence[:4])
    parts: list[str] = []
    if decision.status == "unsupported":
        parts.append(f"The item appears to be {decision.unsupported_material['label'].lower()}, "
                     "which ECOVIA AI does not classify yet, so no category was forced.")
    elif decision.category is None and decision.status != "hazard":
        parts.append("The agent could not identify the item reliably and is asking for more "
                     "detail rather than guessing.")
    else:
        parts.append(f"Classified as {label(decision.category)}")
        if decision.source == "model":
            parts[-1] += f" with {result.confidence:.0%} model confidence."
        elif decision.source == "memory":
            parts[-1] += " based on your earlier correction."
        elif decision.source == "user_material":
            parts[-1] += " because you named the material explicitly."
        else:
            parts[-1] += "."
    if evidence and decision.source == "model" and decision.category == top:
        parts.append(f"The words that pushed the model most towards {label(top)} were {evidence}.")
    if result.runner_up[0]:
        parts.append(f"Second most likely: {label(result.runner_up[0])} "
                     f"({result.runner_up[1]:.0%}).")
    if decision.status == "hazard":
        parts.append("A safety rule was triggered, so the disposal advice focuses on safe handling.")
    parts.append(f"Recommendation: {rec.headline.lower()}.")

    return Evaluation(
        confidence_band=confidence_band(result.confidence),
        explanation=" ".join(parts),
        notes=notes,
        needs_feedback=decision.status in ("uncertain", "clarify") or decision.source == "user_material",
    )
