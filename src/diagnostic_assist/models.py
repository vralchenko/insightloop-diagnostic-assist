"""Domain records. Everything is immutable so a session can be replayed."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


@dataclass(frozen=True)
class Case:
    case_id: str
    equipment_family: str
    equipment_type: str
    created_at: datetime
    language: str
    customer_description: str
    technician_notes: str
    parts_replaced: tuple[str, ...]
    resolution_text: str | None


class Outcome(str, Enum):
    """What a closed case tells us about its cause.

    Only CONFIRMED cases vote for a cause. The others still matter: a high share
    of NO_FAULT_FOUND among the neighbours is useful for the dispatcher, and a
    rising UNLABELLED share means the labelling step is failing.
    """

    CONFIRMED = "confirmed"
    NO_FAULT_FOUND = "no_fault_found"
    UNIT_SWAP = "unit_swap"  # whole unit replaced, real cause never found
    OPEN = "open"  # not resolved yet
    NON_TECHNICAL = "non_technical"  # billing, scheduling, ...
    UNLABELLED = "unlabelled"  # resolved, but the labeller could not map it


@dataclass(frozen=True)
class CauseLabel:
    case_id: str
    outcome: Outcome
    cause_id: str | None  # set only when outcome is CONFIRMED
    source: str  # "parts", "text_rule", "llm": kept for audits

    @property
    def is_diagnostic(self) -> bool:
        return self.outcome is Outcome.CONFIRMED


@dataclass(frozen=True)
class Neighbour:
    case_id: str
    rank: int  # 0-based rank after fusion
    lexical_score: float
    dense_score: float | None
    weight: float  # how much this case counts as evidence, in (0, 1]
    cross_family: bool = False


@dataclass(frozen=True)
class CauseCandidate:
    cause_id: str  # OTHER_CAUSE for "something we have not seen in similar cases"
    probability: float
    evidence: tuple[str, ...]  # case ids that support it, strongest first
    parts: tuple[tuple[str, float], ...]  # parts used in the evidence, with share


@dataclass(frozen=True)
class Question:
    feature_id: str
    text: str
    expected_gain_bits: float
    ask_cost: float = 1.0


@dataclass(frozen=True)
class Diagnosis:
    candidates: tuple[CauseCandidate, ...]
    no_confirmed_cause_share: float  # weight share of NFF, unit swap, open, non-technical
    effective_neighbours: float
    confidence: str  # "high", "medium" or "low"
    recommended_parts: tuple[tuple[str, float], ...] = ()
    used_family_fallback: bool = False


OTHER_CAUSE = "other"
