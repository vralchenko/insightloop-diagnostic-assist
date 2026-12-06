"""Turning closed cases into cause labels.

Nobody labelled this data, so the cause of an old case has to be read out of
what the technician wrote and what was replaced. This is the step I trust
least, which is why every label keeps its source and every non-confirmed
outcome is kept as its own type instead of being forced into a cause.

Production: LlmCauseLabeler (stub below) runs offline on every closed case and
writes a component + failure mode; an offline clustering job groups those into
a per-family cause catalog that a service expert reviews. Here, for the 22
sample cases, RuleBasedLabeler plays that role with a hand-written table. It is
the stand-in for the LLM step, not the proposal.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .llm import LlmClient
from .models import Case, CauseLabel, Outcome
from .text import fold


@dataclass(frozen=True)
class CauseInfo:
    cause_id: str
    title: str
    typical_parts: tuple[str, ...]


# Reviewed cause catalog for the sample. In production: output of clustering
# LLM-extracted (component, failure mode) pairs per equipment family.
CAUSE_CATALOG: dict[str, CauseInfo] = {
    c.cause_id: c
    for c in (
        CauseInfo("electrical/main-contactor", "Main contactor failed (no power to the panel)", ("CONTACTOR-M1",)),
        CauseInfo("electrical/ground-strap", "Loose or corroded ground strap", ()),
        CauseInfo("charging/battery", "Battery failed", ("BATT-95AH",)),
        CauseInfo("charging/alternator", "Alternator not charging", ("ALT-450",)),
        CauseInfo("compressor/valve", "Worn or broken compressor valve (valve plate or reed)", ("VALVEPLATE-CX", "REED-CX")),
        CauseInfo("compressor/conrod-bearing", "Worn connecting rod bearing", ("BEARING-CR-CX",)),
        CauseInfo("cooling/intake-blocked", "Blocked intake screen or cooler fins", ()),
        CauseInfo("hydraulic/boom-rod-seal", "Boom cylinder rod seal leaking", ("SEALKIT-BC-120",)),
        CauseInfo("hydraulic/boom-cylinder", "Boom cylinder scored, cylinder replaced", ("CYL-BOOM-120",)),
        CauseInfo("water/condenser-pump-seal", "Condenser water pump seal failed", ("SEAL-PMP-CH",)),
        CauseInfo("water/fitting", "Corroded or leaking pipe fitting", ("FITTING-22MM",)),
        CauseInfo("refrigerant/leak", "Refrigerant leak, low charge", ("SCHRADER-SUC",)),
        CauseInfo("drain/condensate-blocked", "Blocked condensate drain (not a leak)", ()),
    )
}

# Parts that are used up in many repairs and say nothing about the cause alone.
CONSUMABLE_PREFIXES = ("REFRIG-", "OIL-", "FILTER-", "SEALANT")
WHOLE_UNIT_PREFIXES = ("UNIT-",)

PART_TO_CAUSE: dict[str, str] = {
    part: info.cause_id for info in CAUSE_CATALOG.values() for part in info.typical_parts
}

# Text rules for repairs without parts. Matched on folded notes + resolution.
TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"ground strap|masseband|tresse de masse"), "electrical/ground-strap"),
    (re.compile(r"intake screen|ansauggitter|airflow low"), "cooling/intake-blocked"),
    (re.compile(r"condensate|kondensat"), "drain/condensate-blocked"),
)
NO_FAULT = re.compile(r"no fault found|kein fehler|aucun defaut|nessun guasto")
NON_TECHNICAL = re.compile(r"not a technical issue|billing|invoice|rechnung|facture|fattura")


class CauseLabeler(Protocol):
    def label(self, case: Case) -> CauseLabel: ...


class RuleBasedLabeler:
    """Hand-written labeller for the sample data (stand-in for the LLM step)."""

    def label(self, case: Case) -> CauseLabel:
        if case.resolution_text is None:
            return CauseLabel(case.case_id, Outcome.OPEN, None, "rule")
        text = fold(f"{case.technician_notes} {case.resolution_text}")
        if NON_TECHNICAL.search(text):
            return CauseLabel(case.case_id, Outcome.NON_TECHNICAL, None, "rule")
        if any(p.startswith(WHOLE_UNIT_PREFIXES) for p in case.parts_replaced):
            return CauseLabel(case.case_id, Outcome.UNIT_SWAP, None, "parts")
        for part in case.parts_replaced:
            if part.startswith(CONSUMABLE_PREFIXES):
                continue
            if part in PART_TO_CAUSE:
                return CauseLabel(case.case_id, Outcome.CONFIRMED, PART_TO_CAUSE[part], "parts")
        for pattern, cause_id in TEXT_RULES:
            if pattern.search(text):
                return CauseLabel(case.case_id, Outcome.CONFIRMED, cause_id, "text_rule")
        if NO_FAULT.search(text):
            return CauseLabel(case.case_id, Outcome.NO_FAULT_FOUND, None, "rule")
        return CauseLabel(case.case_id, Outcome.UNLABELLED, None, "rule")


_VALID_LLM_OUTCOMES = {
    Outcome.CONFIRMED.value: Outcome.CONFIRMED,
    Outcome.NO_FAULT_FOUND.value: Outcome.NO_FAULT_FOUND,
    Outcome.UNIT_SWAP.value: Outcome.UNIT_SWAP,
    Outcome.NON_TECHNICAL.value: Outcome.NON_TECHNICAL,
    Outcome.OPEN.value: Outcome.OPEN,
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", fold(text)).strip("-")


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    return cleaned.strip()


def _evidence_in_notes(evidence: str, case: Case) -> bool:
    needle = re.sub(r"\s+", " ", fold(evidence)).strip()
    if not needle:
        return False
    haystack = re.sub(r"\s+", " ", fold(f"{case.technician_notes} {case.resolution_text or ''}")).strip()
    return needle in haystack


class LlmCauseLabeler:
    """Production LLM cause labeller with strict JSON and evidence-quote guardrails.

    When instantiated without a client, raises NotImplementedError (stub mode).
    When given an LlmClient, calls it at temperature 0 and rejects any output
    whose JSON is invalid or whose "evidence" quote does not appear in the
    case's technician notes / resolution text (returning Outcome.UNLABELLED).
    """

    SYSTEM_PROMPT = (
        "You extract the root cause from a closed field-service case. "
        "Respond with valid JSON only, matching exactly:\n"
        '{"outcome": "confirmed|no_fault_found|unit_swap|non_technical|open", '
        '"component": "<short English noun phrase>", '
        '"failure_mode": "<short English failure mode>", '
        '"evidence": "<exact substring from technician_notes or resolution_text>"}'
    )

    def __init__(self, client: LlmClient | None = None, catalog: Mapping[str, CauseInfo] | None = None) -> None:
        self.client = client
        self.catalog = catalog or CAUSE_CATALOG

    def label(self, case: Case) -> CauseLabel:
        if self.client is None:
            raise NotImplementedError("LLM labelling requires a configured LlmClient.")

        source_tag = f"llm:{self.client.model_name}"
        if case.resolution_text is None and not case.technician_notes.strip():
            return CauseLabel(case.case_id, Outcome.OPEN, None, source_tag)

        user_prompt = json.dumps(
            {
                "equipment_family": case.equipment_family,
                "equipment_type": case.equipment_type,
                "technician_notes": case.technician_notes,
                "resolution_text": case.resolution_text,
                "parts_replaced": list(case.parts_replaced),
            },
            ensure_ascii=False,
        )
        try:
            raw = self.client.complete(self.SYSTEM_PROMPT, user_prompt, temperature=0.0)
            parsed = json.loads(_strip_json_fences(raw))
        except (ValueError, KeyError, TypeError):
            return CauseLabel(case.case_id, Outcome.UNLABELLED, None, f"{source_tag}:invalid_json")

        if not isinstance(parsed, dict):
            return CauseLabel(case.case_id, Outcome.UNLABELLED, None, f"{source_tag}:invalid_json")

        outcome = _VALID_LLM_OUTCOMES.get(str(parsed.get("outcome", "")).strip())
        if outcome is None:
            return CauseLabel(case.case_id, Outcome.UNLABELLED, None, f"{source_tag}:invalid_outcome")

        if outcome is not Outcome.CONFIRMED:
            return CauseLabel(case.case_id, outcome, None, source_tag)

        evidence = str(parsed.get("evidence") or "")
        if not _evidence_in_notes(evidence, case):
            return CauseLabel(case.case_id, Outcome.UNLABELLED, None, f"{source_tag}:unverified_evidence")

        cause_id = self._resolve_cause_id(
            str(parsed.get("component") or ""),
            str(parsed.get("failure_mode") or ""),
            case.parts_replaced,
        )
        if not cause_id:
            return CauseLabel(case.case_id, Outcome.UNLABELLED, None, f"{source_tag}:empty_cause")
        return CauseLabel(case.case_id, Outcome.CONFIRMED, cause_id, source_tag)

    def _resolve_cause_id(self, component: str, failure_mode: str, parts: tuple[str, ...]) -> str:
        for part in parts:
            if part in PART_TO_CAUSE:
                return PART_TO_CAUSE[part]
        comp_slug = _slug(component)
        mode_slug = _slug(failure_mode)
        if not comp_slug:
            return ""
        # Match against reviewed catalog titles when component/failure words align.
        for cid, info in self.catalog.items():
            title_folded = fold(info.title)
            if comp_slug.replace("-", " ") in title_folded and (
                not mode_slug or mode_slug.replace("-", " ") in title_folded
            ):
                return cid
        return f"{comp_slug}/{mode_slug}" if mode_slug else comp_slug


def cause_title(cause_id: str) -> str:
    info = CAUSE_CATALOG.get(cause_id)
    return info.title if info else cause_id
