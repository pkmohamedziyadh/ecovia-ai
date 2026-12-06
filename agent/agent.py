"""ECOVIA AI agent: PERCEIVE -> CLASSIFY -> REASON -> DECIDE -> ACT -> EVALUATE -> REMEMBER."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import config
from agent import perception
from agent.classifier import ClassificationResult, WasteClassifier
from agent.evaluation import Evaluation, evaluate
from agent.memory import AgentMemory
from agent.reasoning import Decision, ReasoningEngine, label
from agent.recommendations import Recommendation, RecommendationEngine

CYCLE = ["PERCEIVE", "CLASSIFY", "REASON", "DECIDE", "ACT", "EVALUATE", "REMEMBER"]


@dataclass
class LogEntry:
    step: str
    message: str
    details: list[str] = field(default_factory=list)
    ms: float = 0.0


@dataclass
class AgentResult:
    percept: perception.Percept
    classification: ClassificationResult | None
    decision: Decision
    recommendation: Recommendation
    evaluation: Evaluation
    log: list[LogEntry]
    record_id: int | None = None

    @property
    def category(self) -> str | None:
        return self.decision.category

    @property
    def status(self) -> str:
        return self.decision.status


class EcoviaAgent:
    def __init__(self, db_path: Path | str | None = None, model_path: Path = config.MODEL_PATH):
        self.classifier = WasteClassifier(model_path)
        self.reasoner = ReasoningEngine()
        self.recommender = RecommendationEngine()
        self.memory = AgentMemory(db_path)

    def run(self, text: str, remember: bool = True) -> AgentResult:
        log: list[LogEntry] = []

        def step(name: str, message: str, details: list[str] | None = None, t0: float = 0.0):
            log.append(LogEntry(name, message, details or [], round((time.perf_counter() - t0) * 1000, 2)))

        # 1. PERCEIVE ------------------------------------------------------
        t = time.perf_counter()
        p = perception.perceive(text)
        details = [f"Cleaned text: '{p.cleaned_text}'" if p.cleaned_text else "Cleaned text: (empty)",
                   f"Content words: {', '.join(p.content_tokens) or 'none'}"]
        if p.material_cues:
            details.append("Material cues: " + "; ".join(
                f"{label(c)} ({', '.join(w)})" for c, w in p.material_cues.items()))
        if p.condition_cues:
            details.append("Condition cues: " + ", ".join(p.condition_cues))
        details += [f"Issue: {i}" for i in p.issues]
        step("PERCEIVE", "Input received and analysed" if p.is_valid else "Input rejected", details, t)

        # 2. CLASSIFY -------------------------------------------------------
        t = time.perf_counter()
        result: ClassificationResult | None = None
        if p.is_valid:
            result = self.classifier.predict(p.cleaned_text)
            step("CLASSIFY", f"Model predicts {label(result.category)} ({result.confidence:.0%})",
                 [f"Model input: '{result.model_input}'",
                  "Probabilities: " + ", ".join(f"{label(c)} {pr:.0%}" for c, pr in result.ranking),
                  f"Known vocabulary terms: {', '.join(result.known_terms) or 'none'}"]
                 + ([f"Unseen terms: {', '.join(result.unknown_terms)}"] if result.unknown_terms else []),
                 t)
        else:
            step("CLASSIFY", "Skipped (no usable input)", t0=t)

        # 3. REASON + 4. DECIDE --------------------------------------------
        t = time.perf_counter()
        remembered = self.memory.recall_correction(p.cleaned_text) if p.is_valid else None
        decision = self.reasoner.decide(p, result, remembered)
        step("REASON", "Evidence weighed", decision.reasons
             + ([f"Memory: found earlier correction (record #{remembered['id']})"] if remembered
                else (["Memory: no earlier correction for this description"] if p.is_valid else [])), t)
        t = time.perf_counter()
        decided = {
            "confident": f"Decision: {label(decision.category)} (confident)",
            "uncertain": f"Decision: {label(decision.category)} (uncertain, shown with caution)",
            "clarify": "Decision: ask the user for clarification instead of guessing",
            "hazard": "Decision: hazardous item, special handling required",
            "unsupported": "Decision: material outside supported categories",
            "invalid": "Decision: request a valid description",
        }[decision.status]
        step("DECIDE", decided,
             [f"Hazard level: {decision.hazard_level}", f"Decision source: {decision.source}"]
             + [f"Safety flag: {f.label} [{f.severity}]" for f in decision.safety_flags], t)

        # 5. ACT ------------------------------------------------------------
        t = time.perf_counter()
        rec = self.recommender.recommend(decision)
        step("ACT", f"Recommendation prepared: {rec.headline}",
             [f"Disposal: {rec.disposal_method}", f"Recyclability: {rec.recyclable_label}",
              f"{len(rec.preparation)} preparation steps, {len(rec.precautions)} precautions"], t)

        # 6. EVALUATE -------------------------------------------------------
        t = time.perf_counter()
        ev = evaluate(p, result, decision, rec)
        step("EVALUATE", f"Confidence band: {ev.confidence_band}",
             ev.notes + (["Feedback requested from user"] if ev.needs_feedback else []), t)

        agent_result = AgentResult(p, result, decision, rec, ev, log)

        # 7. REMEMBER -------------------------------------------------------
        t = time.perf_counter()
        if remember and p.raw_text.strip():
            step("REMEMBER", "Storing interaction in memory", [], t)
            rid = self.memory.remember(self._record(agent_result))
            agent_result.record_id = rid
            log[-1].message = f"Stored as history record #{rid}"
            log[-1].ms = round((time.perf_counter() - t) * 1000, 2)
            self.memory.update_log(rid, [asdict(e) for e in log])
        else:
            step("REMEMBER", "Not stored", ["Empty input" if not p.raw_text.strip() else "Storage disabled"], t)
        return agent_result

    @staticmethod
    def _record(r: AgentResult) -> dict[str, Any]:
        return {
            "description": r.percept.raw_text.strip()[: perception.MAX_INPUT_CHARS],
            "cleaned_text": r.percept.cleaned_text,
            "predicted_category": r.classification.category if r.classification else None,
            "final_category": r.decision.category,
            "confidence": round(r.classification.confidence, 4) if r.classification else None,
            "decision_status": r.decision.status,
            "hazard_level": r.decision.hazard_level,
            "safety_flags": [f.id for f in r.decision.safety_flags],
            "recyclable": r.recommendation.recyclable,
            "disposal_action": r.recommendation.disposal_method,
            "explanation": r.evaluation.explanation,
            "activity_log": [asdict(e) for e in r.log],
        }
