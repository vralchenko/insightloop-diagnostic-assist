"""Leave-one-out smoke test on the 22 sample cases.

For every sample case with a confirmed cause: build the engine from the other
21 cases, give it only the customer description and the equipment type, and
check where the true cause ends up. Then simulate the dispatcher answering the
questions from that case's own notes and check again.

This is a smoke test, not evidence. 18 confirmed cases over 13 causes means
most causes have a single example, so a held-out case often has NO other case
with the same cause. Those cases can only be "right" through the "other"
bucket, and they are reported separately. The real evaluation is described in
docs/how_we_know.md.

    PYTHONPATH=src python3 eval/leave_one_out.py [--dense]
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence

from diagnostic_assist.causes import RuleBasedLabeler
from diagnostic_assist.data import load_cases
from diagnostic_assist.features import features_of_case
from diagnostic_assist.models import OTHER_CAUSE
from diagnostic_assist.service import DiagnosticAssist


class CachingEncoder:
    """Encode every text once across the 18 rebuilds."""

    def __init__(self, inner) -> None:
        self.inner, self.cache = inner, {}

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        missing = [t for t in texts if t not in self.cache]
        if missing:
            for t, v in zip(missing, self.inner.encode(missing)):
                self.cache[t] = v
        return [self.cache[t] for t in texts]


def brier(distribution: dict[str, float], truth: str) -> float:
    keys = set(distribution) | {truth}
    return sum((distribution.get(k, 0.0) - (1.0 if k == truth else 0.0)) ** 2 for k in keys)


def ranked_known(distribution: dict[str, float]) -> list[str]:
    return [c for c, _ in sorted(distribution.items(), key=lambda kv: -kv[1]) if c != OTHER_CAUSE]


def run(dense: bool) -> None:
    cases = load_cases()
    labeler = RuleBasedLabeler()
    labels = {c.case_id: labeler.label(c) for c in cases}
    encoder = None
    if dense:
        from diagnostic_assist.retrieval import SentenceTransformerEncoder

        encoder = CachingEncoder(SentenceTransformerEncoder())

    rows = []
    for case in cases:
        label = labels[case.case_id]
        if not label.is_diagnostic:
            continue
        others = [c for c in cases if c.case_id != case.case_id]
        in_corpus = any(labels[o.case_id].cause_id == label.cause_id for o in others)
        truth = label.cause_id if in_corpus else OTHER_CAUSE

        assist = DiagnosticAssist(others, labeler, encoder)
        state = assist.start(case.customer_description, case.equipment_type, case.equipment_family)
        first = dict(state.distribution)
        known_truth = features_of_case(case)
        questions = 0
        while not state.finished and state.next_question is not None:
            q = state.next_question
            state = assist.answer(state, q.feature_id, q.feature_id in known_truth)
            questions += 1
        final = dict(state.distribution)

        # Baseline: no retrieval, just how common each cause is in the family.
        family = Counter(
            labels[o.case_id].cause_id
            for o in others
            if o.equipment_family == case.equipment_family and labels[o.case_id].is_diagnostic
        )
        total = sum(family.values())
        baseline = {c: n / total for c, n in family.items()} if total else {}

        rows.append(
            dict(
                case=case.case_id,
                in_corpus=in_corpus,
                top1=ranked_known(first)[:1] == [label.cause_id],
                top3=label.cause_id in ranked_known(first)[:3],
                top1_after=ranked_known(final)[:1] == [label.cause_id],
                base_top1=ranked_known(baseline)[:1] == [label.cause_id],
                base_top3=label.cause_id in ranked_known(baseline)[:3],
                brier=brier(first, truth),
                brier_after=brier(final, truth),
                base_brier=brier(baseline, truth),
                p_true=first.get(label.cause_id, 0.0),
                p_other=first.get(OTHER_CAUSE, 0.0),
                questions=questions,
            )
        )

    def pct(subset, key):
        return f"{sum(r[key] for r in subset)}/{len(subset)}" if subset else "-"

    def avg(subset, key):
        return f"{sum(r[key] for r in subset) / len(subset):.2f}" if subset else "-"

    seen = [r for r in rows if r["in_corpus"]]
    unseen = [r for r in rows if not r["in_corpus"]]
    print(f"retrieval: {'BM25 + bge-m3 (RRF)' if dense else 'BM25 only'}")
    print(f"confirmed sample cases: {len(rows)}; true cause also present in the other 21: {len(seen)}")
    print("\ncases whose cause exists elsewhere in the sample:")
    print(f"  engine   top-1 {pct(seen, 'top1')}  top-3 {pct(seen, 'top3')}  top-1 after questions {pct(seen, 'top1_after')}")
    print(f"  baseline top-1 {pct(seen, 'base_top1')}  top-3 {pct(seen, 'base_top3')}  (most frequent causes in family)")
    print(f"  mean P(true cause) {avg(seen, 'p_true')}")
    print(f"  Brier (lower is better): engine {avg(seen, 'brier')}, after questions {avg(seen, 'brier_after')}, baseline {avg(seen, 'base_brier')}")
    print("\ncases whose cause appears nowhere else (only 'other' can be right):")
    print(f"  mean P(other) {avg(unseen, 'p_other')}  vs {avg(seen, 'p_other')} on the cases above")
    print(f"  Brier: engine {avg(unseen, 'brier')}, baseline {avg(unseen, 'base_brier')}")
    print(f"\nquestions asked: {sum(r['questions'] for r in rows)} over {len(rows)} cases")
    print("\nper case:")
    for r in rows:
        print(
            f"  {r['case']}  in_corpus={str(r['in_corpus']):5}  top1={str(r['top1']):5}  top3={str(r['top3']):5}"
            f"  P(true)={r['p_true']:.2f}  P(other)={r['p_other']:.2f}  q={r['questions']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    run(parser.parse_args().dense)
