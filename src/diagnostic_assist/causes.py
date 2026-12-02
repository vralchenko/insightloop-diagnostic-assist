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

import re
from dataclasses import dataclass
from typing import Protocol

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


class LlmCauseLabeler:
    """STUB. What the production labeller does.

    Runs offline (batch for the initial 100k, then per closed case from the
    intake queue). One call per case to a small model (Claude Haiku class on
    Bedrock), temperature 0, input = family, type, technician notes,
    resolution text, parts. Output must validate against:

        {"outcome": "confirmed|no_fault_found|unit_swap|non_technical|open",
         "component": "<short English noun phrase, e.g. 'main contactor'>",
         "failure_mode": "<e.g. 'coil open', 'worn', 'loose/corroded'>",
         "evidence": "<the words in the notes that support it>"}

    Invalid JSON or an evidence string that does not occur in the notes ->
    outcome UNLABELLED (counted, never guessed). The (component, failure_mode)
    strings are then embedded and clustered per family (agglomerative,
    cosine distance threshold tuned on a reviewed sample) into cause ids. A
    service expert reviews the top clusters per family once; after that new
    cases are assigned to the nearest existing cluster, and cases far from every
    cluster go to a weekly "new cause?" review list.

    Rough cost: ~700 input + ~60 output tokens per case. 100k cases is a
    one-off batch in the order of 100 USD at Haiku-class prices; 500 a day is
    noise. The real risk is quality, not cost: see docs/how_we_know.md.
    """

    def label(self, case: Case) -> CauseLabel:  # pragma: no cover - stub
        raise NotImplementedError("LLM labelling is described, not implemented, in this take-home.")


def cause_title(cause_id: str) -> str:
    info = CAUSE_CATALOG.get(cause_id)
    return info.title if info else cause_id
