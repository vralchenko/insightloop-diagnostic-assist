"""The session the dispatcher works in: describe, answer a few questions, get causes.

Fast path (must be < 3 s p95): retrieval + estimate + question choice. All of it
is in-memory arithmetic over ~50 neighbours; the only remote call is the query
embedding (~100-300 ms).

Deep path (may take longer, streamed after the first answer): an LLM writes a
short explanation that cites the supporting cases. Stubbed in explain().
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .causes import CauseLabeler
from .estimator import CausePrior, EstimatorConfig, estimate, make_diagnosis
from .features import features_of_case, features_of_text
from .models import Case, CauseLabel, Diagnosis, Neighbour, Question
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
    ) -> None:
        self.cases = {c.case_id: c for c in cases}
        self.labels: dict[str, CauseLabel] = {c.case_id: labeler.label(c) for c in cases}
        self.prior = CausePrior(cases, self.labels, estimator_config.type_shrinkage)
        self.retriever = HybridRetriever(cases, encoder, retrieval_config)
        self.case_features = {c.case_id: features_of_case(c) for c in cases}
        self.family_of_type = {c.equipment_type: c.equipment_family for c in cases}
        self.config = estimator_config
        self.max_questions = max_questions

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

    # ---- deep path (stub) -------------------------------------------------

    def explain(self, state: SessionState) -> str:  # pragma: no cover - stub
        """STUB. Real version: one LLM call (Sonnet class, Bedrock), streamed.

        Input: the description, the answers, the top 3 causes with their
        probabilities and the 2 to 3 strongest evidence cases per cause
        (description, notes, parts). Output: 3 to 5 sentences for the
        dispatcher and a checklist for the technician, each line citing a case
        id. The model may phrase, but must not change the probabilities or add
        causes; a post-check rejects text that mentions a cause id or part that
        is not in the input.
        """
        raise NotImplementedError

