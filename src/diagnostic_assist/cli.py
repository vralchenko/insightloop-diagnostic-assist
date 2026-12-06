"""Command line entry points.

    python -m diagnostic_assist demo [--dense]
        The walk-through from docs/product.md: case C-48377 ("Maschine startet
        nicht, keine Anzeige am Display") is held out and treated as new. The
        dispatcher's answers are simulated from that case's own notes.

    python -m diagnostic_assist diagnose "text" --type CX-450 [--dense]
        Interactive: answer the questions with y / n / ?.

    python -m diagnostic_assist serve [--dense] [--port 8000] [--db diagnostic_assist.db]
        Start the local HTTP API and dispatcher UI.
"""

from __future__ import annotations

import argparse
import sys

from .causes import RuleBasedLabeler, cause_title
from .data import load_cases
from .features import features_of_case
from .models import OTHER_CAUSE
from .service import DiagnosticAssist, SessionState

WALKTHROUGH_CASE = "C-48377"


def render(state: SessionState) -> str:
    d = state.diagnosis
    lines = [f"  confidence: {d.confidence} (effective similar cases: {d.effective_neighbours:.1f})"]
    for c in d.candidates:
        title = "Something else (not seen in similar cases)" if c.cause_id == OTHER_CAUSE else cause_title(c.cause_id)
        line = f"  {c.probability:5.0%}  {title}"
        if c.evidence:
            line += f"  [cases: {', '.join(c.evidence[:3])}]"
        if c.parts:
            line += f"  parts: {', '.join(f'{p} ({s:.0%})' for p, s in c.parts[:2])}"
        lines.append(line)
    if d.recommended_parts:
        lines.append(
            "  van parts: " + ", ".join(f"{p} ({prob:.0%})" for p, prob in d.recommended_parts[:4])
        )
    if d.used_family_fallback:
        lines.append("  note: unknown equipment family — used cross-family fallback at reduced weight")
    if d.no_confirmed_cause_share >= 0.05:
        lines.append(
            f"  note: {d.no_confirmed_cause_share:.0%} of the similar-case weight ended with no confirmed cause"
            " (no fault found, unit swap, open)"
        )
    return "\n".join(lines)


def _encoder(dense: bool, db_path: str | None = None):
    if not dense:
        return None
    from .retrieval import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder()
    if db_path:
        from .store import SqliteEmbeddingCache

        return SqliteEmbeddingCache(enc, db_path=db_path)
    return enc


def demo(dense: bool) -> int:
    cases = load_cases()
    new_case = next(c for c in cases if c.case_id == WALKTHROUGH_CASE)
    others = [c for c in cases if c.case_id != WALKTHROUGH_CASE]
    assist = DiagnosticAssist(others, RuleBasedLabeler(), _encoder(dense))
    truth = features_of_case(new_case)  # what the technician later found, used to simulate answers

    print(f"New case ({new_case.equipment_type}, {new_case.language}): {new_case.customer_description!r}")
    print(f"Retrieval: BM25{' + bge-m3 dense, RRF' if dense else ' only (run with --dense for multilingual)'}\n")
    state = assist.start(new_case.customer_description, new_case.equipment_type, new_case.equipment_family)
    print("Step 1, first answer:")
    print(render(state))
    step = 2
    while not state.finished and state.next_question is not None:
        q = state.next_question
        answer = q.feature_id in truth
        print(f"\n  ask: {q.text}  (worth {q.expected_gain_bits:.2f} bits)")
        print(f"  dispatcher answers: {'yes' if answer else 'no'}")
        state = assist.answer(state, q.feature_id, answer)
        print(f"\nStep {step}:")
        print(render(state))
        step += 1
    print(f"\nStopped: {state.stop_reason}.")
    print(f"What the technician actually found: {new_case.technician_notes} Parts: {', '.join(new_case.parts_replaced)}")
    return 0


def diagnose(text: str, equipment_type: str, family: str | None, dense: bool) -> int:
    assist = DiagnosticAssist(load_cases(), RuleBasedLabeler(), _encoder(dense))
    state = assist.start(text, equipment_type, family)
    print(render(state))
    while not state.finished and state.next_question is not None:
        reply = input(f"\n{state.next_question.text} [y/n/?] ").strip().lower()
        answer = True if reply.startswith("y") else False if reply.startswith("n") else None
        state = assist.answer(state, state.next_question.feature_id, answer)
        print(render(state))
    print(f"\nStopped: {state.stop_reason}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diagnostic_assist")
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo")
    p_demo.add_argument("--dense", action="store_true")
    p_diag = sub.add_parser("diagnose")
    p_diag.add_argument("text")
    p_diag.add_argument("--type", required=True, dest="equipment_type")
    p_diag.add_argument("--family", default=None, help="needed only for a type that is not in the sample")
    p_diag.add_argument("--dense", action="store_true")
    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--dense", action="store_true")
    p_serve.add_argument("--db", default="diagnostic_assist.db")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return demo(args.dense)
    if args.command == "serve":
        from .web import serve

        serve(host=args.host, port=args.port, dense=args.dense, db_path=args.db)
        return 0
    return diagnose(args.text, args.equipment_type, args.family, args.dense)


if __name__ == "__main__":
    sys.exit(main())
