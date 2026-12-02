"""The labeller must not force a cause onto cases that do not have one."""

from diagnostic_assist.models import Outcome


def by_id(cases, labeler):
    return {c.case_id: labeler.label(c) for c in cases}


def test_valve_plate_and_reed_are_the_same_cause(cases, labeler):
    labels = by_id(cases, labeler)
    assert labels["C-48899"].cause_id == labels["C-49437"].cause_id == "compressor/valve"


def test_cases_without_a_confirmed_cause_are_kept_apart(cases, labeler):
    labels = by_id(cases, labeler)
    assert labels["C-49203"].outcome is Outcome.UNIT_SWAP  # warranty swap, never stripped down
    assert labels["C-49301"].outcome is Outcome.NO_FAULT_FOUND
    assert labels["C-49118"].outcome is Outcome.NON_TECHNICAL  # invoice dispute
    assert labels["C-48801"].outcome is Outcome.OPEN  # resolution_text is null
    for cid in ("C-49203", "C-49301", "C-49118", "C-48801"):
        assert labels[cid].cause_id is None


def test_repairs_without_parts_are_labelled_from_text(cases, labeler):
    labels = by_id(cases, labeler)
    assert labels["C-48590"].cause_id == "electrical/ground-strap"
    assert labels["C-48590"].source == "text_rule"
    assert labels["C-48712"].cause_id == "drain/condensate-blocked"  # "oil puddle" was condensate


def test_consumables_do_not_decide_the_cause(cases, labeler):
    labels = by_id(cases, labeler)
    assert labels["C-49355"].cause_id == "refrigerant/leak"  # SCHRADER-SUC, not REFRIG-R410A


def test_every_sample_case_gets_a_label_and_none_is_unlabelled(cases, labeler):
    labels = by_id(cases, labeler)
    assert len(labels) == 22
    assert not [cid for cid, lab in labels.items() if lab.outcome is Outcome.UNLABELLED]
