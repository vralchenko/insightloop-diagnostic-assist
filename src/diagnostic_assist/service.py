"""The session the dispatcher works in: describe, answer a few questions, get causes.

Fast path (must be < 3 s p95): retrieval + estimate + question choice. All of it
is in-memory arithmetic over ~50 neighbours; the only remote call is the query
embedding (~100-300 ms).

Deep path (may take longer, streamed after the first answer): an LLM writes a
short explanation that cites the supporting cases. Stubbed in explain().
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .causes import CAUSE_CATALOG, CauseLabeler, cause_title
from .estimator import CausePrior, EstimatorConfig, estimate, make_diagnosis
from .features import FEATURES_BY_ID, features_of_case, features_of_text
from .llm import LlmClient
from .models import OTHER_CAUSE, Case, CauseLabel, Diagnosis, Neighbour, Question
from .questions import best_question, likelihood_for, update
from .retrieval import HybridRetriever, RetrievalConfig, TextEncoder


@dataclass(frozen=True)
class SessionState:
    description: str
    equipment_family: str
    equipment_type: str
    neighbours: tuple[Neighbour, ...]
    distribution: Mapping[str, float]
    evidence: Mapping[str, tuple[str, ...]]
    no_confirmed_cause_share: float
    effective_neighbours: float
    known_features: frozenset[str]  # mentioned in the description or already answered
    present_features: frozenset[str]  # known to be true: mentioned, or answered "yes"
    answers: tuple[tuple[str, bool | None], ...]
    diagnosis: Diagnosis
    next_question: Question | None
    finished: bool
    stop_reason: str


class DiagnosticAssist:
    def __init__(
        self,
        cases: Sequence[Case],
        labeler: CauseLabeler,
        encoder: TextEncoder | None = None,
        retrieval_config: RetrievalConfig = RetrievalConfig(),
        estimator_config: EstimatorConfig = EstimatorConfig(),
        max_questions: int = 3,
        llm_client: LlmClient | None = None,
    ) -> None:
        self.cases = {c.case_id: c for c in cases}
        self.labels: dict[str, CauseLabel] = {c.case_id: labeler.label(c) for c in cases}
        self.prior = CausePrior(cases, self.labels, estimator_config.type_shrinkage)
        self.retriever = HybridRetriever(cases, encoder, retrieval_config)
        self.case_features = {c.case_id: features_of_case(c) for c in cases}
        self.family_of_type = {c.equipment_type: c.equipment_family for c in cases}
        self.config = estimator_config
        self.max_questions = max_questions
        self.llm_client = llm_client

    # ---- fast path -------------------------------------------------------

    def start(self, description: str, equipment_type: str, equipment_family: str | None = None) -> SessionState:
        family = equipment_family or self.family_of_type.get(equipment_type, "")
        neighbours = tuple(self.retriever.search(description, family))
        distribution, diagnosis = estimate(
            neighbours, self.labels, self.cases, self.prior, family, equipment_type, self.config
        )
        evidence = {c.cause_id: c.evidence for c in diagnosis.candidates}
        # Features already in the description are not asked again. They are NOT
        # applied as an update: retrieval already used that text, so it would
        # count the same evidence twice.
        state = SessionState(
            description=description,
            equipment_family=family,
            equipment_type=equipment_type,
            neighbours=neighbours,
            distribution=distribution,
            evidence=evidence,
            no_confirmed_cause_share=diagnosis.no_confirmed_cause_share,
            effective_neighbours=diagnosis.effective_neighbours,
            known_features=features_of_text(description),
            present_features=features_of_text(description),
            answers=(),
            diagnosis=diagnosis,
            next_question=None,
            finished=False,
            stop_reason="",
        )
        return self._choose_next(state)

    def answer(self, state: SessionState, feature_id: str, answer: bool | None) -> SessionState:
        """answer=None means "don't know": recorded, no update."""
        distribution = state.distribution
        if answer is not None:
            likelihood = likelihood_for(feature_id, state.neighbours, self.labels, self.case_features)
            distribution = update(distribution, likelihood, answer)
        diagnosis = make_diagnosis(
            distribution,
            state.evidence,
            self.cases,
            state.no_confirmed_cause_share,
            state.effective_neighbours,
            self.config,
            used_family_fallback=state.diagnosis.used_family_fallback,
        )
        state = replace(
            state,
            distribution=distribution,
            diagnosis=diagnosis,
            known_features=state.known_features | {feature_id},
            present_features=state.present_features | ({feature_id} if answer else set()),
            answers=state.answers + ((feature_id, answer),),
        )
        return self._choose_next(state)

    def _choose_next(self, state: SessionState) -> SessionState:
        top = state.diagnosis.candidates[0].probability if state.diagnosis.candidates else 0.0
        if top >= self.config.high_top_probability and state.diagnosis.candidates[0].cause_id != "other":
            return replace(state, next_question=None, finished=True, stop_reason="confident enough")
        if len(state.answers) >= self.max_questions:
            return replace(state, next_question=None, finished=True, stop_reason="question limit reached")
        question, _ = best_question(
            state.distribution,
            state.neighbours,
            self.labels,
            self.case_features,
            state.known_features,
            state.present_features,
        )
        if question is None:
            return replace(state, next_question=None, finished=True, stop_reason="no question would help")
        return replace(state, next_question=question, finished=False, stop_reason="")

    # ---- deep path --------------------------------------------------------

    _EXPLAIN_SYSTEM_PROMPT = (
        "You are a field-service dispatch assistant. Summarize the diagnosis in 3 to 5 concise sentences "
        "for the dispatcher, followed by a short technician checklist where every step cites an exact case ID "
        "(e.g. C-48211). Rules: do NOT change probabilities, do NOT invent new causes or parts, and ONLY cite "
        "case IDs and part codes present in the provided JSON."
    )

    def explain(self, state: SessionState, llm_client: LlmClient | None = None) -> str:
        """Generate a dispatcher summary and technician checklist with strict reference guardrails."""
        client = llm_client or self.llm_client
        if client is None:
            raise NotImplementedError("LLM explanation requires a configured LlmClient.")

        top_causes = [c for c in state.diagnosis.candidates if c.cause_id != OTHER_CAUSE][:3]
        allowed_cases = {cid for c in top_causes for cid in c.evidence[:3]}
        allowed_causes = {c.cause_id for c in top_causes}
        allowed_parts = {p for cid in allowed_cases for p in self.cases[cid].parts_replaced}

        context = {
            "equipment_type": state.equipment_type,
            "equipment_family": state.equipment_family,
            "customer_description": state.description,
            "answers": [
                {
                    "feature_id": fid,
                    "question": FEATURES_BY_ID[fid].question if fid in FEATURES_BY_ID else fid,
                    "answer": "yes" if ans is True else "no" if ans is False else "unknown",
                }
                for fid, ans in state.answers
            ],
            "confidence": state.diagnosis.confidence,
            "no_confirmed_cause_share": round(state.diagnosis.no_confirmed_cause_share, 2),
            "top_causes": [
                {
                    "cause_id": c.cause_id,
                    "title": cause_title(c.cause_id),
                    "probability": round(c.probability, 2),
                    "cases": [
                        {
                            "case_id": cid,
                            "customer_description": self.cases[cid].customer_description,
                            "technician_notes": self.cases[cid].technician_notes,
                            "parts_replaced": list(self.cases[cid].parts_replaced),
                        }
                        for cid in c.evidence[:3]
                    ],
                }
                for c in top_causes
            ],
            "recommended_parts": [
                {"part_id": p, "probability": round(prob, 2)} for p, prob in state.diagnosis.recommended_parts[:5]
            ],
        }
        text = client.complete(self._EXPLAIN_SYSTEM_PROMPT, json.dumps(context, ensure_ascii=False), temperature=0.0)
        self._validate_explanation(text, state, allowed_cases, allowed_causes, allowed_parts)
        return text.strip()

    def _validate_explanation(
        self,
        text: str,
        state: SessionState,
        allowed_cases: set[str],
        allowed_causes: set[str],
        allowed_parts: set[str],
    ) -> None:
        cited_cases = set(re.findall(r"\bC-\d+\b", text))
        bad_cases = cited_cases - allowed_cases
        if bad_cases:
            raise ValueError(f"Explanation cited unknown case IDs: {sorted(bad_cases)}")

        bad_causes = [cid for cid in CAUSE_CATALOG if cid in text and cid not in allowed_causes]
        if bad_causes:
            raise ValueError(f"Explanation mentioned causes not in top results: {sorted(bad_causes)}")

        ignored_tokens = (
            {state.equipment_type}
            | {c.equipment_type for c in self.cases.values()}
            | set(re.findall(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)+\b", state.description))
        )
        for cid in allowed_cases:
            c = self.cases[cid]
            ignored_tokens.update(
                re.findall(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)+\b", f"{c.customer_description} {c.technician_notes}")
            )
        mentioned_parts = set(re.findall(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)+\b", text))
        bad_parts = mentioned_parts - allowed_parts - ignored_tokens
        if bad_parts:
            raise ValueError(f"Explanation mentioned parts not in evidence: {sorted(bad_parts)}")

    def grounded_summary(self, state: SessionState) -> str:
        """Deterministic fallback summary when no LLM API key is configured."""
        d = state.diagnosis
        top = [c for c in d.candidates if c.cause_id != OTHER_CAUSE][:3]
        if not top:
            return (
                f"No confirmed historical cause matched {state.equipment_type} ({d.confidence} confidence). "
                "Inspect onsite and log findings to expand the catalog."
            )
        lead = top[0]
        parts_txt = (
            ", ".join(f"{p} ({prob:.0%})" for p, prob in d.recommended_parts[:3])
            if d.recommended_parts
            else "none recorded"
        )
        lines = [
            f"Top suspect for {state.equipment_type}: {cause_title(lead.cause_id)} "
            f"({lead.probability:.0%}, {d.confidence} confidence across {d.effective_neighbours:.1f} effective cases).",
            f"Recommended van parts: {parts_txt}.",
        ]
        if d.no_confirmed_cause_share >= 0.05:
            lines.append(
                f"Caution: {d.no_confirmed_cause_share:.0%} of similar-case weight had no confirmed cause — "
                "consider a quick remote check before dispatch."
            )
        lines.append("Technician checklist:")
        for c in top:
            cites = ", ".join(c.evidence[:2]) if c.evidence else "family history only"
            c_parts = ", ".join(p for p, _ in c.parts[:2]) or "no part needed"
            lines.append(f"- Check {cause_title(c.cause_id)} ({c.probability:.0%}; parts: {c_parts}; ref: {cites}).")
        return "\n".join(lines)

