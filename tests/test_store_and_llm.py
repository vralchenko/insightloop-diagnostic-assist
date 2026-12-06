"""Tests for SQLite persistence, LLM guardrails, and the local dispatcher web API."""

from __future__ import annotations

import io
import json

import pytest

from diagnostic_assist.causes import LlmCauseLabeler
from diagnostic_assist.models import Outcome
from diagnostic_assist.service import DiagnosticAssist
from diagnostic_assist.store import SessionStore, SqliteEmbeddingCache
from diagnostic_assist.web import DISPATCHER_HTML, DispatcherApp, _make_handler


class CountingEncoder:
    def __init__(self, model_name: str, inner) -> None:
        self.model_name = model_name
        self.inner = inner
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return self.inner.encode(texts)


class FakeLlmClient:
    def __init__(self, responses: list[str], model_name: str = "fake-llm") -> None:
        self.responses = list(responses)
        self.model_name = model_name

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        return self.responses.pop(0)


def test_sqlite_embedding_cache_hits_disk_and_separates_models(tmp_path, encoder):
    db = tmp_path / "cache.db"
    inner_a = CountingEncoder("model-a", encoder)
    cache_a = SqliteEmbeddingCache(inner_a, db)
    v1 = cache_a.encode(["Unit won't start", "Water leak"])
    v2 = cache_a.encode(["Unit won't start", "Water leak"])
    assert inner_a.calls == 1
    assert v1 == v2
    cache_a.close()

    # Re-open with same model -> zero encoder calls
    inner_a2 = CountingEncoder("model-a", encoder)
    cache_a2 = SqliteEmbeddingCache(inner_a2, db)
    v3 = cache_a2.encode(["Unit won't start"])
    assert inner_a2.calls == 0
    assert v3[0] == v1[0]

    # Different model name -> does not reuse old model's vectors
    inner_b = CountingEncoder("model-b", encoder)
    cache_b = SqliteEmbeddingCache(inner_b, db)
    cache_b.encode(["Unit won't start"])
    assert inner_b.calls == 1
    assert cache_b.cached_models() == {"model-a", "model-b"}
    cache_a2.close()
    cache_b.close()


def test_session_store_persists_steps_explanation_and_dispatch(tmp_path, cases, labeler, encoder):
    store = SessionStore(tmp_path / "sessions.db")
    assist = DiagnosticAssist(cases, labeler, encoder)
    state = assist.start("Maschine startet nicht, keine Anzeige am Display.", "CX-450", "Air Compressor CX")
    saved = store.save_session("sess-1", state)
    assert saved["session_id"] == "sess-1"
    assert saved["state"]["equipment_type"] == "CX-450"

    store.save_explanation("sess-1", "Summary citing C-48211.")
    store.record_dispatch("sess-1", "electrical/main-contactor", ["CONTACTOR-M1"])
    loaded = store.get_session("sess-1")
    assert loaded is not None
    assert loaded["explanation_text"] == "Summary citing C-48211."
    assert loaded["dispatched_cause_id"] == "electrical/main-contactor"
    assert loaded["dispatched_parts"] == ["CONTACTOR-M1"]
    assert len(store.list_sessions()) == 1
    store.close()


def test_llm_cause_labeler_validates_evidence_and_json(cases):
    contactor_case = next(c for c in cases if c.case_id == "C-48211")
    nff_case = next(c for c in cases if c.case_id == "C-49301")

    with pytest.raises(NotImplementedError):
        LlmCauseLabeler().label(contactor_case)

    valid_client = FakeLlmClient(
        [
            json.dumps(
                {
                    "outcome": "confirmed",
                    "component": "main contactor",
                    "failure_mode": "coil open",
                    "evidence": "Main contactor coil open.",
                }
            ),
            json.dumps({"outcome": "no_fault_found", "component": "", "failure_mode": "", "evidence": ""}),
        ]
    )
    llm_labeler = LlmCauseLabeler(valid_client)
    res_ok = llm_labeler.label(contactor_case)
    assert res_ok.outcome is Outcome.CONFIRMED
    assert res_ok.cause_id == "electrical/main-contactor"
    assert llm_labeler.label(nff_case).outcome is Outcome.NO_FAULT_FOUND

    hallucinating = LlmCauseLabeler(
        FakeLlmClient(
            [
                json.dumps(
                    {
                        "outcome": "confirmed",
                        "component": "main contactor",
                        "failure_mode": "coil open",
                        "evidence": "Completely fabricated text not in notes",
                    }
                ),
                "not valid json at all",
            ]
        )
    )
    assert hallucinating.label(contactor_case).outcome is Outcome.UNLABELLED
    assert hallucinating.label(contactor_case).outcome is Outcome.UNLABELLED


def test_explain_enforces_reference_guardrails(cases, labeler, encoder):
    others = [c for c in cases if c.case_id != "C-48377"]
    assist = DiagnosticAssist(others, labeler, encoder)
    state = assist.start("Maschine startet nicht, keine Anzeige am Display.", "CX-450", "Air Compressor CX")

    with pytest.raises(NotImplementedError):
        assist.explain(state)

    good = FakeLlmClient(["Check main contactor first based on C-48211; pack CONTACTOR-M1."])
    text = assist.explain(state, llm_client=good)
    assert "C-48211" in text

    bad_case = FakeLlmClient(["Looks like C-99999."])
    with pytest.raises(ValueError, match="unknown case IDs"):
        assist.explain(state, llm_client=bad_case)

    bad_part = FakeLlmClient(["Bring FLUX-CAPACITOR-99 based on C-48211."])
    with pytest.raises(ValueError, match="parts not in evidence"):
        assist.explain(state, llm_client=bad_part)

    assert "C-48211" in assist.grounded_summary(state)


def test_web_app_api_and_http_handler(tmp_path, cases, labeler, encoder):
    store = SessionStore(tmp_path / "web.db")
    assist = DiagnosticAssist(cases, labeler, encoder)
    app = DispatcherApp(assist, store, dense_enabled=False, llm_enabled=False)

    meta = app.handle_meta()
    assert meta.status == 200
    assert meta.body["case_count"] == 22
    assert len(meta.body["cases"]) == 22

    started = app.handle_start(
        {
            "description": "Maschine startet nicht, keine Anzeige am Display.",
            "equipment_type": "CX-450",
            "equipment_family": "Air Compressor CX",
        }
    )
    assert started.status == 200
    sid = started.body["session_id"]
    q = started.body["state"]["next_question"]
    if q is not None:
        answered = app.handle_answer({"session_id": sid, "feature_id": q["feature_id"], "answer": False})
        assert answered.status == 200

    explained = app.handle_explain({"session_id": sid})
    assert explained.status == 200
    assert explained.body["source"] == "grounded_fallback"

    dispatched = app.handle_dispatch({"session_id": sid})
    assert dispatched.status == 200
    assert app.handle_case("C-48211").status == 200
    assert app.handle_sessions().body["sessions"][0]["session_id"] == sid

    # Verify HTTP handler routing (GET / and GET /api/meta) without opening a socket
    handler_cls = _make_handler(app)

    class _FakeSocket:
        def __init__(self, raw_request: bytes) -> None:
            self._rfile = io.BytesIO(raw_request)
            self._wfile = io.BytesIO()

        def makefile(self, mode: str, *args, **kwargs):
            return self._rfile if "r" in mode else self._wfile

        def sendall(self, data: bytes) -> None:
            self._wfile.write(data)

    sock_html = _FakeSocket(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
    handler_cls(sock_html, ("127.0.0.1", 0), None)
    raw_html_resp = sock_html._wfile.getvalue().decode("utf-8")
    assert "200 OK" in raw_html_resp
    assert "InsightLoop Diagnostic Assist" in raw_html_resp
    assert "InsightLoop Diagnostic Assist" in DISPATCHER_HTML

    sock_meta = _FakeSocket(b"GET /api/meta HTTP/1.1\r\nHost: localhost\r\n\r\n")
    handler_cls(sock_meta, ("127.0.0.1", 0), None)
    raw_meta_resp = sock_meta._wfile.getvalue().decode("utf-8")
    assert "200 OK" in raw_meta_resp
    body = json.loads(raw_meta_resp.split("\r\n\r\n", 1)[1])
    assert body["case_count"] == 22

    store.close()
