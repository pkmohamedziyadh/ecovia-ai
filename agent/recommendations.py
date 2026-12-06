"""ACT: build practical disposal guidance from the configurable knowledge base."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import config
from agent.reasoning import Decision, label


@dataclass
class Recommendation:
    category: str | None
    display_name: str
    material_info: str
    recyclable: bool | None          # True / False / None = depends
    disposal_method: str
    preparation: list[str] = field(default_factory=list)
    precautions: list[str] = field(default_factory=list)
    environmental_benefit: str = ""
    local_notice: str = ""
    headline: str = ""

    @property
    def recyclable_label(self) -> str:
        if self.recyclable is True and self.category == "organic":
            return "Compostable"
        return {True: "Recyclable", False: "Not recyclable in standard bins"}.get(
            self.recyclable, "Depends on local scheme")


@lru_cache(maxsize=2)
def load_disposal_rules(path: str = str(config.DISPOSAL_RULES_PATH)) -> dict:
    return json.loads(Path(path).read_text())


class RecommendationEngine:
    def __init__(self, rules_path: Path = config.DISPOSAL_RULES_PATH):
        data = load_disposal_rules(str(rules_path))
        self.rules: dict = data["categories"]
        self.notice: str = data["_meta"]["local_rules_notice"]
        missing = set(config.CATEGORIES) - set(self.rules)
        if missing:
            raise ValueError(f"No disposal rules for categories: {sorted(missing)}")

    def recommend(self, decision: Decision) -> Recommendation:
        if decision.status == "invalid":
            return Recommendation(None, "No result", "", None,
                                  "Describe the item so the agent can analyse it.",
                                  headline="Input needed")

        flags = decision.safety_flags
        critical = [f for f in flags if f.severity == "critical"]

        if decision.status == "unsupported" and decision.unsupported_material:
            m = decision.unsupported_material
            return Recommendation(
                None, f"{m['label']} (not yet supported)",
                f"{m['label']} is outside ECOVIA AI's five supported categories.", None,
                m["advice"], precautions=[p for f in flags for p in f.precautions],
                local_notice=self.notice, headline="Outside supported categories")

        if decision.category is None and not critical:
            return Recommendation(
                None, "Needs clarification", "", None,
                "Not enough information for a safe recommendation. Please answer the questions "
                "below or add detail (material, what it was used for, condition).",
                precautions=["When in doubt, do not put an item in recycling: one wrong item can "
                             "contaminate a whole batch."],
                local_notice=self.notice, headline="More detail needed")

        base = self.rules.get(decision.category, {}) if decision.category else {}
        rec = Recommendation(
            category=decision.category,
            display_name=base.get("display_name", "Special handling required"),
            material_info=base.get("material_info", ""),
            recyclable=base.get("default_recyclable"),
            disposal_method=base.get("disposal_method", ""),
            preparation=list(base.get("preparation", [])),
            precautions=list(base.get("precautions", [])),
            environmental_benefit=base.get("environmental_benefit", ""),
            local_notice=self.notice,
        )

        # Safety flags refine or override the category guidance, most severe first.
        overriding = next((f for f in flags if f.override_disposal), None)
        if overriding:
            rec.disposal_method = overriding.override_disposal
            if overriding.severity == "critical":
                rec.preparation = []  # generic recycling prep would be misleading
                rec.environmental_benefit = ""
        for f in reversed(flags):
            rec.precautions = f.precautions + rec.precautions
        explicit = [f.recyclable for f in flags if f.recyclable is not None]
        if False in explicit:
            rec.recyclable = False
        elif any(f.recyclable is None and f.override_disposal for f in flags):
            rec.recyclable = None
        if decision.status == "hazard":
            rec.recyclable = False
            rec.display_name = (f"{rec.display_name} - special handling" if decision.category
                                else "Hazardous - special handling")
        if decision.unsupported_material:
            m = decision.unsupported_material
            rec.precautions.append(f"{m['label']} parts: {m['advice']}")

        rec.precautions = list(dict.fromkeys(rec.precautions))  # de-duplicate, keep order
        rec.headline = self._headline(decision, rec)
        return rec

    @staticmethod
    def _headline(decision: Decision, rec: Recommendation) -> str:
        if decision.status == "hazard":
            return "Special handling required"
        if rec.recyclable is True:
            return {"organic": "Compost or use the food/garden waste bin",
                    "electronic": "Take to an e-waste collection point"}.get(
                decision.category, f"Recycle as {label(decision.category).lower()}")
        if rec.recyclable is False:
            return "Do not place in standard recycling"
        return "Check your local scheme"
