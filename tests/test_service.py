"""End to end on the sample: the walk-through from docs/product.md."""

from diagnostic_assist.service import DiagnosticAssist


def walkthrough(cases, labeler, encoder):
    new_case = next(c for c in cases if c.case_id == "C-48377")
    others = [c for c in cases if c.case_id != "C-48377"]
    return new_case, DiagnosticAssist(others, labeler, encoder)


def test_german_dead_machine_finds_the_electrical_look_alikes(cases, labeler, encoder):
    """The fake encoder cannot rank them like bge-m3 does (see the demo), but the
    English "won't start / dead panel" cases must be the ones that vote."""
    new_case, assist = walkthrough(cases, labeler, encoder)
    state = assist.start(new_case.customer_description, new_case.equipment_type, new_case.equipment_family)
    top_two = {c.cause_id for c in state.diagnosis.candidates[:2]}
    assert top_two == {"electrical/main-contactor", "electrical/ground-strap"}
    contactor = next(c for c in state.diagnosis.candidates if c.cause_id == "electrical/main-contactor")
    assert contactor.evidence == ("C-48211",)
    assert contactor.parts == (("CONTACTOR-M1", 1.0),)


def test_the_panel_is_not_asked_about_when_the_customer_already_said_it(cases, labeler, encoder):
    new_case, assist = walkthrough(cases, labeler, encoder)
    state = assist.start(new_case.customer_description, new_case.equipment_type, new_case.equipment_family)
    assert "panel_dark" in state.known_features
    assert state.next_question is None or state.next_question.feature_id != "panel_dark"


def test_session_ends_within_the_question_limit(cases, labeler, encoder):
    new_case, assist = walkthrough(cases, labeler, encoder)
    state = assist.start(new_case.customer_description, new_case.equipment_type, new_case.equipment_family)
    while not state.finished:
        state = assist.answer(state, state.next_question.feature_id, False)
    assert len(state.answers) <= assist.max_questions
    assert state.stop_reason


def test_dont_know_does_not_change_the_distribution(cases, labeler, encoder):
    new_case, assist = walkthrough(cases, labeler, encoder)
    state = assist.start(new_case.customer_description, new_case.equipment_type, new_case.equipment_family)
    after = assist.answer(state, "visible_corrosion", None)
    assert after.distribution == state.distribution
    assert ("visible_corrosion", None) in after.answers


def test_a_machine_that_does_not_start_is_not_asked_about_load_or_noise(cases, labeler, encoder):
    new_case, assist = walkthrough(cases, labeler, encoder)
    state = assist.start(new_case.customer_description, new_case.equipment_type, new_case.equipment_family)
    assert "no_start" in state.present_features
    asked = []
    while not state.finished:
        asked.append(state.next_question.feature_id)
        state = assist.answer(state, state.next_question.feature_id, False)
    assert not set(asked) & {"worse_under_load", "overheating", "knocking", "code_e207"}
