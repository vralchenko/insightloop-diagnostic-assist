"""Question choice: ask what separates the likely causes, update by Bayes."""

from diagnostic_assist.models import OTHER_CAUSE, CauseLabel, Neighbour, Outcome
from diagnostic_assist.questions import entropy, expected_gain, feature_likelihoods, update


def test_entropy_of_a_certain_and_a_fair_distribution():
    assert entropy({"a": 1.0}) == 0.0
    assert abs(entropy({"a": 0.5, "b": 0.5}) - 1.0) < 1e-9


def test_a_feature_every_cause_shares_is_worth_nothing():
    dist = {"a": 0.5, "b": 0.5}
    assert abs(expected_gain(dist, {"a": 0.7, "b": 0.7, OTHER_CAUSE: 0.7})) < 1e-9


def test_a_separating_feature_is_worth_more_than_a_weak_one():
    dist = {"a": 0.5, "b": 0.5}
    strong = expected_gain(dist, {"a": 0.9, "b": 0.1, OTHER_CAUSE: 0.5})
    weak = expected_gain(dist, {"a": 0.6, "b": 0.4, OTHER_CAUSE: 0.5})
    assert strong > weak > 0


def test_answer_moves_probability_towards_the_matching_cause():
    dist = {"a": 0.4, "b": 0.4, OTHER_CAUSE: 0.2}
    lik = {"a": 0.9, "b": 0.1, OTHER_CAUSE: 0.3}
    yes = update(dist, lik, True)
    no = update(dist, lik, False)
    assert yes["a"] > dist["a"] > no["a"]
    assert abs(sum(yes.values()) - 1.0) < 1e-9


def test_likelihoods_are_smoothed_towards_the_base_rate():
    labels = {
        "a": CauseLabel("a", Outcome.CONFIRMED, "A", "t"),
        "b": CauseLabel("b", Outcome.CONFIRMED, "B", "t"),
        "c": CauseLabel("c", Outcome.CONFIRMED, "B", "t"),
    }
    neighbours = [Neighbour(cid, i, 1.0, None, 1.0) for i, cid in enumerate("abc")]
    lik = feature_likelihoods(neighbours, labels, {"a": frozenset({"code_e207"})}, "code_e207")
    # one case out of three has the code
    assert 0 < lik["B"] < lik[OTHER_CAUSE] < lik["A"] < 1


def test_running_only_questions_are_skipped_when_the_machine_is_dead():
    from diagnostic_assist.questions import best_question

    labels = {
        "a": CauseLabel("a", Outcome.CONFIRMED, "A", "t"),
        "b": CauseLabel("b", Outcome.CONFIRMED, "B", "t"),
    }
    neighbours = [Neighbour("a", 0, 1.0, None, 1.0), Neighbour("b", 1, 1.0, None, 1.0)]
    features = {"a": frozenset({"worse_under_load"}), "b": frozenset()}
    dist = {"A": 0.45, "B": 0.45, OTHER_CAUSE: 0.1}
    q_running, _ = best_question(dist, neighbours, labels, features, already_known=())
    q_dead, _ = best_question(dist, neighbours, labels, features, already_known=(), known_present={"no_start"})
    assert q_running is not None and q_running.feature_id == "worse_under_load"
    assert q_dead is None or q_dead.feature_id != "worse_under_load"


def test_question_cost_prefers_cheaper_check_when_gains_match(monkeypatch):
    from diagnostic_assist import questions as qmod
    from diagnostic_assist.features import Feature

    custom_features = (
        Feature("expensive", "Expensive check?", (), ask_cost=2.0),
        Feature("cheap", "Cheap check?", (), ask_cost=1.0),
    )
    monkeypatch.setattr(qmod, "FEATURES", custom_features)
    labels = {
        "a": CauseLabel("a", Outcome.CONFIRMED, "A", "t"),
        "b": CauseLabel("b", Outcome.CONFIRMED, "B", "t"),
    }
    neighbours = [Neighbour("a", 0, 1.0, None, 1.0), Neighbour("b", 1, 1.0, None, 1.0)]
    features = {
        "a": frozenset({"expensive", "cheap"}),
        "b": frozenset(),
    }
    dist = {"A": 0.45, "B": 0.45, OTHER_CAUSE: 0.1}
    q, _ = qmod.best_question(dist, neighbours, labels, features, already_known=())
    assert q is not None
    assert q.feature_id == "cheap"
    assert q.ask_cost == 1.0
