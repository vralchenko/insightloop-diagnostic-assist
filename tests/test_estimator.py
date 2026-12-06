"""Probabilities: sum to one, stay humble on thin evidence, trace back to cases."""

from datetime import datetime, timezone

from diagnostic_assist.estimator import CausePrior, EstimatorConfig, estimate
from diagnostic_assist.models import OTHER_CAUSE, Case, CauseLabel, Neighbour, Outcome


def case(cid, typ="T1", family="F", parts=()):
    return Case(cid, family, typ, datetime(2026, 1, 1, tzinfo=timezone.utc), "en", "", "", tuple(parts), "fixed")


def confirmed(cid, cause):
    return CauseLabel(cid, Outcome.CONFIRMED, cause, "test")


def neighbour(cid, rank, weight):
    return Neighbour(cid, rank, 1.0, None, weight)


def setup(n_a=3, n_b=1):
    cases = [case(f"a{i}", parts=("PART-A",)) for i in range(n_a)] + [case(f"b{i}") for i in range(n_b)]
    labels = {c.case_id: confirmed(c.case_id, "A" if c.case_id.startswith("a") else "B") for c in cases}
    prior = CausePrior(cases, labels, type_shrinkage=10)
    return {c.case_id: c for c in cases}, labels, prior


def test_distribution_sums_to_one_and_has_an_other_bucket():
    cases, labels, prior = setup()
    neighbours = [neighbour("a0", 0, 1.0), neighbour("b0", 1, 0.8)]
    dist, diagnosis = estimate(neighbours, labels, cases, prior, "F", "T1")
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    assert OTHER_CAUSE in dist
    assert abs(sum(c.probability for c in diagnosis.candidates) - 1.0) < 1e-9


def test_other_shrinks_as_evidence_grows():
    cases, labels, prior = setup(n_a=8)
    thin, _ = estimate([neighbour("a0", 0, 1.0)], labels, cases, prior, "F", "T1")
    rich_n = [neighbour(f"a{i}", i, 1.0) for i in range(8)]
    rich, _ = estimate(rich_n, labels, cases, prior, "F", "T1")
    assert rich[OTHER_CAUSE] < thin[OTHER_CAUSE]
    assert rich["A"] > thin["A"]


def test_no_neighbours_falls_back_to_the_family_prior_not_to_all_other():
    cases, labels, prior = setup()
    dist, diagnosis = estimate([], labels, cases, prior, "F", "T1")
    assert dist[OTHER_CAUSE] == 0.5
    assert dist["A"] > dist["B"] > 0
    assert diagnosis.confidence == "low"


def test_non_diagnostic_neighbours_do_not_vote_but_are_reported():
    cases, labels, prior = setup()
    cases["nff"] = case("nff")
    labels = dict(labels, nff=CauseLabel("nff", Outcome.NO_FAULT_FOUND, None, "test"))
    dist, diagnosis = estimate([neighbour("nff", 0, 1.0), neighbour("b0", 1, 0.8)], labels, cases, prior, "F", "T1")
    assert diagnosis.no_confirmed_cause_share > 0.5
    assert dist["B"] > dist["A"]


def test_sparse_type_borrows_from_its_family():
    cases = {c.case_id: c for c in [case("a0", "BIG"), case("a1", "BIG"), case("a2", "BIG"), case("b0", "RARE")]}
    labels = {"a0": confirmed("a0", "A"), "a1": confirmed("a1", "A"), "a2": confirmed("a2", "A"), "b0": confirmed("b0", "B")}
    prior = CausePrior(cases.values(), labels, type_shrinkage=10)
    # One RARE case says B, but 10 "virtual" family cases (75% A) keep A in play.
    assert prior.probability("A", "F", "RARE") > 0.6
    assert prior.probability("B", "F", "RARE") < 0.4


def test_candidates_carry_evidence_and_parts():
    cases, labels, prior = setup()
    _, diagnosis = estimate([neighbour("a0", 0, 1.0), neighbour("a1", 1, 0.8)], labels, cases, prior, "F", "T1")
    top = diagnosis.candidates[0]
    assert top.cause_id == "A"
    assert top.evidence == ("a0", "a1")
    assert top.parts == (("PART-A", 1.0),)


def test_confidence_is_low_when_evidence_is_thin():
    cases, labels, prior = setup()
    config = EstimatorConfig(min_effective_neighbours=2.0)
    _, diagnosis = estimate([neighbour("a0", 0, 1.0)], labels, cases, prior, "F", "T1", config)
    assert diagnosis.confidence == "low"


def test_recommended_parts_aggregates_expected_demand_across_causes():
    cases = {
        "a0": case("a0", parts=("SHARED-PART", "PART-A")),
        "b0": case("b0", parts=("SHARED-PART",)),
    }
    labels = {"a0": confirmed("a0", "A"), "b0": confirmed("b0", "B")}
    prior = CausePrior(cases.values(), labels, type_shrinkage=10)
    dist, diagnosis = estimate([neighbour("a0", 0, 1.0), neighbour("b0", 1, 1.0)], labels, cases, prior, "F", "T1")
    parts = dict(diagnosis.recommended_parts)
    expected_shared = dist["A"] + dist["B"]
    assert abs(parts["SHARED-PART"] - expected_shared) < 1e-9
    assert abs(parts["PART-A"] - dist["A"]) < 1e-9
    assert diagnosis.recommended_parts[0][0] == "SHARED-PART"
