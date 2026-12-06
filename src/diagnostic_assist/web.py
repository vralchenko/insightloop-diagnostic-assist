"""Zero-dependency HTTP API and single-page dispatcher UI.

Run with:
    python -m diagnostic_assist serve [--dense] [--port 8000]
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .causes import RuleBasedLabeler
from .data import load_cases
from .llm import auto_llm_client
from .models import OTHER_CAUSE
from .service import DiagnosticAssist, SessionState
from .store import SessionStore, SqliteEmbeddingCache, serialize_state

SAMPLE_PRESETS = (
    {
        "label": "DE: Maschine startet nicht (C-48377)",
        "equipment_type": "CX-450",
        "equipment_family": "Air Compressor CX",
        "description": "Maschine startet nicht, keine Anzeige am Display.",
    },
    {
        "label": "EN: Water leaking (CH-200)",
        "equipment_type": "CH-200",
        "equipment_family": "Water Chiller CH",
        "description": "Water leaking from the machine.",
    },
    {
        "label": "IT: E207 + rumore (CX-450)",
        "equipment_type": "CX-450",
        "equipment_family": "Air Compressor CX",
        "description": "Il compressore si surriscalda dopo circa 20 minuti e fa un rumore metallico. Sul display appare E207.",
    },
    {
        "label": "New family fallback test",
        "equipment_type": "GEN-900",
        "equipment_family": "Generator GEN",
        "description": "Unit won't start at all. No lights on the panel.",
    },
)


@dataclass
class HttpResult:
    status: int
    body: dict[str, Any]


class DispatcherApp:
    """Pure request/response router for the diagnostic API, backed by SQLite."""

    def __init__(
        self,
        assist: DiagnosticAssist,
        store: SessionStore,
        dense_enabled: bool = False,
        llm_enabled: bool = False,
    ) -> None:
        self.assist = assist
        self.store = store
        self.dense_enabled = dense_enabled
        self.llm_enabled = llm_enabled
        self.sessions: dict[str, SessionState] = {}

    def handle_meta(self) -> HttpResult:
        types_by_family: dict[str, list[str]] = {}
        for c in self.assist.cases.values():
            types = types_by_family.setdefault(c.equipment_family, [])
            if c.equipment_type not in types:
                types.append(c.equipment_type)
        for types in types_by_family.values():
            types.sort()
        return HttpResult(
            HTTPStatus.OK,
            {
                "case_count": len(self.assist.cases),
                "dense_enabled": self.dense_enabled,
                "llm_enabled": self.llm_enabled,
                "families": {fam: types for fam, types in sorted(types_by_family.items())},
                "presets": list(SAMPLE_PRESETS),
                "cases": [
                    {
                        "case_id": c.case_id,
                        "equipment_type": c.equipment_type,
                        "equipment_family": c.equipment_family,
                        "language": c.language,
                        "customer_description": c.customer_description,
                    }
                    for c in sorted(self.assist.cases.values(), key=lambda x: x.case_id)
                ],
            },
        )

    def handle_start(self, payload: dict[str, Any]) -> HttpResult:
        description = str(payload.get("description") or "").strip()
        equipment_type = str(payload.get("equipment_type") or "").strip()
        equipment_family = payload.get("equipment_family")
        family = str(equipment_family).strip() if equipment_family else None
        if not description or not equipment_type:
            return HttpResult(HTTPStatus.BAD_REQUEST, {"error": "description and equipment_type are required"})

        session_id = uuid.uuid4().hex[:12]
        state = self.assist.start(description, equipment_type, family)
        self.sessions[session_id] = state
        self.store.save_session(session_id, state)
        return HttpResult(HTTPStatus.OK, {"session_id": session_id, "state": serialize_state(state)})

    def handle_answer(self, payload: dict[str, Any]) -> HttpResult:
        session_id = str(payload.get("session_id") or "").strip()
        feature_id = str(payload.get("feature_id") or "").strip()
        if session_id not in self.sessions:
            return HttpResult(HTTPStatus.NOT_FOUND, {"error": "session not found"})
        if not feature_id:
            return HttpResult(HTTPStatus.BAD_REQUEST, {"error": "feature_id is required"})
        answer_val = payload.get("answer")
        if answer_val not in (True, False, None):
            return HttpResult(HTTPStatus.BAD_REQUEST, {"error": "answer must be true, false, or null"})

        state = self.assist.answer(self.sessions[session_id], feature_id, answer_val)
        self.sessions[session_id] = state
        self.store.save_session(session_id, state)
        return HttpResult(HTTPStatus.OK, {"session_id": session_id, "state": serialize_state(state)})

    def handle_explain(self, payload: dict[str, Any]) -> HttpResult:
        session_id = str(payload.get("session_id") or "").strip()
        if session_id not in self.sessions:
            return HttpResult(HTTPStatus.NOT_FOUND, {"error": "session not found"})
        state = self.sessions[session_id]
        source = "grounded_fallback"
        warning = None
        if self.assist.llm_client is not None:
            try:
                text = self.assist.explain(state)
                source = f"llm:{self.assist.llm_client.model_name}"
            except Exception as exc:
                text = self.assist.grounded_summary(state)
                warning = f"LLM explanation rejected or failed ({exc}); showing grounded summary."
        else:
            text = self.assist.grounded_summary(state)
        self.store.save_explanation(session_id, text)
        return HttpResult(HTTPStatus.OK, {"session_id": session_id, "explanation": text, "source": source, "warning": warning})

    def handle_dispatch(self, payload: dict[str, Any]) -> HttpResult:
        session_id = str(payload.get("session_id") or "").strip()
        if session_id not in self.sessions:
            return HttpResult(HTTPStatus.NOT_FOUND, {"error": "session not found"})
        state = self.sessions[session_id]
        top_cause = next(
            (c.cause_id for c in state.diagnosis.candidates if c.cause_id != OTHER_CAUSE),
            OTHER_CAUSE,
        )
        cause_id = str(payload.get("cause_id") or top_cause)
        parts = payload.get("parts")
        if not isinstance(parts, list):
            parts = [p for p, _ in state.diagnosis.recommended_parts[:3]]
        parts_list = [str(p) for p in parts]
        self.store.record_dispatch(session_id, cause_id, parts_list)
        return HttpResult(
            HTTPStatus.OK,
            {"session_id": session_id, "dispatched_cause_id": cause_id, "dispatched_parts": parts_list},
        )

    def handle_case(self, case_id: str) -> HttpResult:
        c = self.assist.cases.get(case_id)
        if c is None:
            return HttpResult(HTTPStatus.NOT_FOUND, {"error": "case not found"})
        label = self.assist.labels.get(case_id)
        return HttpResult(
            HTTPStatus.OK,
            {
                "case_id": c.case_id,
                "equipment_family": c.equipment_family,
                "equipment_type": c.equipment_type,
                "language": c.language,
                "created_at": c.created_at.isoformat(),
                "customer_description": c.customer_description,
                "technician_notes": c.technician_notes,
                "parts_replaced": list(c.parts_replaced),
                "resolution_text": c.resolution_text,
                "label": (
                    {
                        "outcome": label.outcome.value,
                        "cause_id": label.cause_id,
                        "source": label.source,
                    }
                    if label is not None
                    else None
                ),
            },
        )

    def handle_sessions(self) -> HttpResult:
        return HttpResult(HTTPStatus.OK, {"sessions": self.store.list_sessions(limit=20)})


def _make_handler(app: DispatcherApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send_html(DISPATCHER_HTML)
                return
            if path == "/api/meta":
                self._send_result(app.handle_meta())
                return
            if path == "/api/sessions":
                self._send_result(app.handle_sessions())
                return
            if path.startswith("/api/cases/"):
                case_id = unquote(path[len("/api/cases/") :])
                self._send_result(app.handle_case(case_id))
                return
            self._send_result(HttpResult(HTTPStatus.NOT_FOUND, {"error": "not found"}))

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                self._send_result(HttpResult(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"}))
                return
            if not isinstance(payload, dict):
                self._send_result(HttpResult(HTTPStatus.BAD_REQUEST, {"error": "JSON object expected"}))
                return

            if path == "/api/diagnose/start":
                self._send_result(app.handle_start(payload))
            elif path == "/api/diagnose/answer":
                self._send_result(app.handle_answer(payload))
            elif path == "/api/diagnose/explain":
                self._send_result(app.handle_explain(payload))
            elif path == "/api/diagnose/dispatch":
                self._send_result(app.handle_dispatch(payload))
            else:
                self._send_result(HttpResult(HTTPStatus.NOT_FOUND, {"error": "not found"}))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_result(self, res: HttpResult) -> None:
            data = json.dumps(res.body, ensure_ascii=False).encode("utf-8")
            self.send_response(res.status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_html(self, html: str) -> None:
            data = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def build_app(
    dense: bool = False,
    db_path: str | Path = "diagnostic_assist.db",
) -> DispatcherApp:
    cases = load_cases()
    encoder = None
    if dense:
        from .retrieval import SentenceTransformerEncoder

        encoder = SqliteEmbeddingCache(SentenceTransformerEncoder(), db_path=db_path)
    llm_client = auto_llm_client(purpose="explain")
    assist = DiagnosticAssist(cases, RuleBasedLabeler(), encoder=encoder, llm_client=llm_client)
    store = SessionStore(db_path=db_path)
    return DispatcherApp(assist=assist, store=store, dense_enabled=dense, llm_enabled=llm_client is not None)


def serve(host: str = "127.0.0.1", port: int = 8000, dense: bool = False, db_path: str | Path = "diagnostic_assist.db") -> None:
    app = build_app(dense=dense, db_path=db_path)
    server = ThreadingHTTPServer((host, port), _make_handler(app))
    mode = "BM25 + bge-m3 (cached)" if dense else "BM25 only"
    llm_mode = app.assist.llm_client.model_name if app.assist.llm_client else "grounded fallback (no API key)"
    print(f"InsightLoop Diagnostic Assist UI: http://{host}:{port}")
    print(f"Retrieval: {mode} | Explanation: {llm_mode} | SQLite: {db_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
        app.store.close()


DISPATCHER_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>InsightLoop Diagnostic Assist</title>
  <style>
    :root {
      --bg: #f4f6f9; --card: #ffffff; --ink: #111827; --muted: #6b7280;
      --border: #e5e7eb; --accent: #2563eb; --accent-soft: #eff6ff;
      --warn-bg: #fffbeb; --warn-ink: #92400e; --warn-border: #fde68a;
      --ok-bg: #ecfdf5; --ok-ink: #065f46; --low-bg: #fef2f2; --low-ink: #991b1b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--ink); }
    header { background: #0f172a; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 17px; font-weight: 600; }
    .badges { display: flex; gap: 8px; font-size: 12px; }
    .badge { padding: 3px 9px; border-radius: 999px; background: rgba(255,255,255,0.12); }
    main { max-width: 1120px; margin: 20px auto; padding: 0 16px; display: grid; grid-template-columns: 1fr 1.15fr; gap: 18px; }
    @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 16px; }
    h2 { margin: 0 0 12px; font-size: 15px; }
    label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin: 10px 0 4px; }
    input, select, textarea { width: 100%; padding: 9px 11px; border: 1px solid var(--border); border-radius: 7px; font-size: 14px; font-family: inherit; }
    textarea { min-height: 82px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
    button { cursor: pointer; border-radius: 7px; border: 1px solid var(--border); background: #fff; padding: 8px 13px; font-size: 13px; font-weight: 500; }
    button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    button.chip { font-size: 12px; padding: 5px 9px; background: var(--accent-soft); color: var(--accent); border-color: #bfdbfe; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .q-box { background: var(--accent-soft); border: 1px solid #bfdbfe; border-radius: 9px; padding: 14px; }
    .q-meta { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
    .q-text { font-size: 15px; font-weight: 600; margin-bottom: 12px; }
    .q-actions { display: flex; gap: 8px; }
    .cause-item { margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }
    .cause-item:last-child { border-bottom: none; margin-bottom: 0; }
    .cause-head { display: flex; justify-content: space-between; font-size: 14px; font-weight: 600; margin-bottom: 5px; }
    .bar-bg { height: 8px; background: #e5e7eb; border-radius: 999px; overflow: hidden; margin-bottom: 6px; }
    .bar-fill { height: 100%; background: var(--accent); }
    .bar-other { background: #9ca3af; }
    .cause-meta { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .case-link { color: var(--accent); text-decoration: underline; cursor: pointer; background: none; border: none; padding: 0; font-size: 12px; }
    .alert { padding: 10px 12px; border-radius: 8px; font-size: 13px; margin-bottom: 12px; background: var(--warn-bg); color: var(--warn-ink); border: 1px solid var(--warn-border); }
    .conf { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; text-transform: uppercase; }
    .conf-high { background: var(--ok-bg); color: var(--ok-ink); }
    .conf-medium { background: var(--warn-bg); color: var(--warn-ink); }
    .conf-low { background: var(--low-bg); color: var(--low-ink); }
    .parts-list { display: flex; flex-wrap: wrap; gap: 8px; }
    .part-pill { padding: 5px 10px; border-radius: 7px; background: #f3f4f6; font-size: 13px; border: 1px solid var(--border); }
    pre.summary { white-space: pre-wrap; font-family: inherit; font-size: 13px; line-height: 1.5; background: #f9fafb; padding: 12px; border-radius: 8px; border: 1px solid var(--border); margin: 8px 0 0; }
    .history-item { font-size: 12px; padding: 6px 0; border-bottom: 1px dashed var(--border); color: var(--muted); }
    dialog { border: 1px solid var(--border); border-radius: 10px; max-width: 560px; width: 92%; padding: 18px; }
    dialog::backdrop { background: rgba(15, 23, 42, 0.45); }
  </style>
</head>
<body>
  <header>
    <h1>InsightLoop Diagnostic Assist</h1>
    <div class="badges" id="headerBadges"></div>
  </header>
  <main>
    <section>
      <div class="card">
        <h2>1. Incoming Call</h2>
        <div class="presets" id="presets"></div>
        <label for="casePicker">Or load any of the 22 sample cases</label>
        <select id="casePicker">
          <option value="">-- Select a case from dataset --</option>
        </select>
        <div class="row">
          <div>
            <label for="eqType">Equipment Type</label>
            <input id="eqType" list="typeList" placeholder="e.g. CX-450" value="CX-450" />
            <datalist id="typeList"></datalist>
          </div>
          <div>
            <label for="eqFamily">Equipment Family</label>
            <input id="eqFamily" list="familyList" placeholder="Auto or custom family" value="Air Compressor CX" />
            <datalist id="familyList"></datalist>
          </div>
        </div>
        <label for="desc">Customer Description (any language)</label>
        <textarea id="desc" placeholder="What is the customer reporting?"></textarea>
        <div style="margin-top: 12px; display: flex; gap: 8px;">
          <button class="primary" id="startBtn">Analyze Call</button>
          <button id="clearBtn">Reset</button>
        </div>
      </div>

      <div class="card" id="questionCard" style="display:none;">
        <h2>2. Clarifying Question</h2>
        <div id="questionArea"></div>
        <div id="answerHistory" style="margin-top: 10px;"></div>
      </div>

      <div class="card">
        <h2>Recent Saved Sessions (SQLite)</h2>
        <div id="recentSessions" class="history-item">No sessions recorded yet.</div>
      </div>
    </section>

    <section>
      <div class="card" id="resultCard" style="display:none;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
          <h2 style="margin:0;">Probable Root Causes</h2>
          <span id="confBadge"></span>
        </div>
        <div id="alertsArea"></div>
        <div id="causesArea"></div>
      </div>

      <div class="card" id="partsCard" style="display:none;">
        <h2>Van Parts Checklist (Expected Demand)</h2>
        <div class="parts-list" id="partsArea"></div>
        <div style="margin-top: 14px; display:flex; gap:8px; align-items:center;">
          <button class="primary" id="dispatchBtn">Use for Dispatch</button>
          <button id="explainBtn">Generate Technician Brief</button>
          <span id="dispatchStatus" style="font-size:12px; color:var(--ok-ink);"></span>
        </div>
        <div id="explainArea"></div>
      </div>
    </section>
  </main>

  <dialog id="caseModal">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <strong id="modalTitle">Case</strong>
      <button onclick="document.getElementById('caseModal').close()">Close</button>
    </div>
    <div id="modalBody" style="font-size:13px; line-height:1.5;"></div>
  </dialog>

  <script>
    let currentSessionId = null;
    let currentState = null;
    let typeToFamily = {};
    let casesById = {};

    async function api(url, method = 'GET', body = null) {
      const opts = { method, headers: { 'Content-Type': 'application/json' } };
      if (body !== null) opts.body = JSON.stringify(body);
      const res = await fetch(url, opts);
      return await res.json();
    }

    async function init() {
      const meta = await api('/api/meta');
      document.getElementById('headerBadges').innerHTML = `
        <span class="badge">${meta.case_count} cases</span>
        <span class="badge">${meta.dense_enabled ? 'BM25 + bge-m3' : 'BM25 only'}</span>
        <span class="badge">${meta.llm_enabled ? 'LLM enabled' : 'Offline grounded mode'}</span>
      `;
      const famList = document.getElementById('familyList');
      const typList = document.getElementById('typeList');
      for (const [fam, types] of Object.entries(meta.families)) {
        famList.innerHTML += `<option value="${fam}">`;
        for (const t of types) {
          typeToFamily[t] = fam;
          typList.innerHTML += `<option value="${t}">`;
        }
      }
      const presetsEl = document.getElementById('presets');
      meta.presets.forEach(p => {
        const btn = document.createElement('button');
        btn.className = 'chip';
        btn.textContent = p.label;
        btn.onclick = () => {
          document.getElementById('casePicker').value = '';
          document.getElementById('eqType').value = p.equipment_type;
          document.getElementById('eqFamily').value = p.equipment_family;
          document.getElementById('desc').value = p.description;
        };
        presetsEl.appendChild(btn);
      });
      const picker = document.getElementById('casePicker');
      (meta.cases || []).forEach(c => {
        casesById[c.case_id] = c;
        const opt = document.createElement('option');
        opt.value = c.case_id;
        const shortDesc = c.customer_description.length > 52
          ? c.customer_description.slice(0, 52) + '...'
          : c.customer_description;
        opt.textContent = `${c.case_id} [${c.language} · ${c.equipment_type}] — ${shortDesc}`;
        picker.appendChild(opt);
      });
      picker.addEventListener('change', (e) => {
        const c = casesById[e.target.value];
        if (!c) return;
        document.getElementById('eqType').value = c.equipment_type;
        document.getElementById('eqFamily').value = c.equipment_family;
        document.getElementById('desc').value = c.customer_description;
      });
      refreshSessions();
    }

    document.getElementById('eqType').addEventListener('change', (e) => {
      const fam = typeToFamily[e.target.value.trim()];
      if (fam) document.getElementById('eqFamily').value = fam;
    });

    document.getElementById('startBtn').onclick = async () => {
      const res = await api('/api/diagnose/start', 'POST', {
        equipment_type: document.getElementById('eqType').value,
        equipment_family: document.getElementById('eqFamily').value,
        description: document.getElementById('desc').value,
      });
      if (res.error) { alert(res.error); return; }
      currentSessionId = res.session_id;
      currentState = res.state;
      document.getElementById('explainArea').innerHTML = '';
      document.getElementById('dispatchStatus').textContent = '';
      renderState();
      refreshSessions();
    };

    document.getElementById('clearBtn').onclick = () => {
      currentSessionId = null;
      currentState = null;
      document.getElementById('desc').value = '';
      document.getElementById('questionCard').style.display = 'none';
      document.getElementById('resultCard').style.display = 'none';
      document.getElementById('partsCard').style.display = 'none';
    };

    async function sendAnswer(featureId, answer) {
      const res = await api('/api/diagnose/answer', 'POST', {
        session_id: currentSessionId, feature_id: featureId, answer: answer,
      });
      if (res.error) { alert(res.error); return; }
      currentState = res.state;
      renderState();
      refreshSessions();
    }

    document.getElementById('explainBtn').onclick = async () => {
      const res = await api('/api/diagnose/explain', 'POST', { session_id: currentSessionId });
      if (res.error) { alert(res.error); return; }
      const warn = res.warning ? `<div class="alert">${res.warning}</div>` : '';
      document.getElementById('explainArea').innerHTML = `${warn}<pre class="summary">${res.explanation}</pre>`;
    };

    document.getElementById('dispatchBtn').onclick = async () => {
      const res = await api('/api/diagnose/dispatch', 'POST', { session_id: currentSessionId });
      if (res.error) { alert(res.error); return; }
      document.getElementById('dispatchStatus').textContent =
        `Saved to work order (${res.dispatched_cause_id})`;
      refreshSessions();
    };

    async function openCase(caseId) {
      const c = await api('/api/cases/' + encodeURIComponent(caseId));
      document.getElementById('modalTitle').textContent = `${c.case_id} (${c.equipment_type}, ${c.language})`;
      document.getElementById('modalBody').innerHTML = `
        <p><strong>Customer:</strong> ${c.customer_description}</p>
        <p><strong>Technician notes:</strong> ${c.technician_notes || '—'}</p>
        <p><strong>Parts replaced:</strong> ${(c.parts_replaced || []).join(', ') || 'None'}</p>
        <p><strong>Resolution:</strong> ${c.resolution_text || 'Open'}</p>
        <p><strong>Label:</strong> ${c.label ? c.label.outcome + (c.label.cause_id ? ' (' + c.label.cause_id + ')' : '') : '—'}</p>
      `;
      document.getElementById('caseModal').showModal();
    }

    function renderState() {
      const s = currentState;
      const d = s.diagnosis;
      document.getElementById('questionCard').style.display = 'block';
      document.getElementById('resultCard').style.display = 'block';
      document.getElementById('partsCard').style.display = 'block';

      const badge = document.getElementById('confBadge');
      badge.className = 'conf conf-' + d.confidence;
      badge.textContent = `${d.confidence} (${d.effective_neighbours.toFixed(1)} eff. cases)`;

      let alerts = '';
      if (d.used_family_fallback) {
        alerts += `<div class="alert">New/unknown equipment family: falling back to all families at 50% evidence weight.</div>`;
      }
      if (d.no_confirmed_cause_share >= 0.05) {
        alerts += `<div class="alert">${Math.round(d.no_confirmed_cause_share * 100)}% of similar-case weight ended with no confirmed cause (no fault found / unit swap / open). Consider a remote check first.</div>`;
      }
      document.getElementById('alertsArea').innerHTML = alerts;

      const causesEl = document.getElementById('causesArea');
      causesEl.innerHTML = d.candidates.map(c => {
        const pct = Math.round(c.probability * 100);
        const isOther = c.cause_id === 'other';
        const casesHtml = c.evidence.slice(0, 3).map(id => `<button class="case-link" onclick="openCase('${id}')">${id}</button>`).join(', ');
        const partsHtml = c.parts.slice(0, 2).map(p => `${p.part_id} (${Math.round(p.share * 100)}%)`).join(', ');
        return `
          <div class="cause-item">
            <div class="cause-head"><span>${c.title}</span><span>${pct}%</span></div>
            <div class="bar-bg"><div class="bar-fill ${isOther ? 'bar-other' : ''}" style="width:${pct}%"></div></div>
            <div class="cause-meta">
              ${casesHtml ? `<span>Cases: ${casesHtml}</span>` : ''}
              ${partsHtml ? `<span>Parts: ${partsHtml}</span>` : ''}
            </div>
          </div>
        `;
      }).join('');

      const partsEl = document.getElementById('partsArea');
      partsEl.innerHTML = d.recommended_parts.length
        ? d.recommended_parts.map(p => `<span class="part-pill"><strong>${p.part_id}</strong> · ${Math.round(p.probability * 100)}%</span>`).join('')
        : '<span style="font-size:13px; color:var(--muted);">No replacement parts required in supporting cases.</span>';

      const qArea = document.getElementById('questionArea');
      if (s.finished || !s.next_question) {
        qArea.innerHTML = `<div class="q-box"><strong>Session complete:</strong> ${s.stop_reason || 'done'}.</div>`;
      } else {
        const q = s.next_question;
        qArea.innerHTML = `
          <div class="q-box">
            <div class="q-meta">Info gain: ${q.expected_gain_bits} bits · Check cost: ${q.ask_cost}x</div>
            <div class="q-text">${q.text}</div>
            <div class="q-actions">
              <button class="primary" onclick="sendAnswer('${q.feature_id}', true)">Yes</button>
              <button onclick="sendAnswer('${q.feature_id}', false)">No</button>
              <button onclick="sendAnswer('${q.feature_id}', null)">Don't know</button>
            </div>
          </div>
        `;
      }
      document.getElementById('answerHistory').innerHTML = s.answers.map(a =>
        `<div class="history-item">Answered <strong>${a.feature_id}</strong>: ${a.answer === true ? 'Yes' : a.answer === false ? 'No' : "Don't know"}</div>`
      ).join('');
    }

    async function refreshSessions() {
      const data = await api('/api/sessions');
      const el = document.getElementById('recentSessions');
      if (!data.sessions || !data.sessions.length) {
        el.textContent = 'No sessions recorded yet.';
        return;
      }
      el.innerHTML = data.sessions.slice(0, 5).map(s => {
        const top = s.state.diagnosis.candidates[0];
        const status = s.dispatched_cause_id ? `Dispatched: ${s.dispatched_cause_id}` : (top ? `Top: ${top.cause_id} (${Math.round(top.probability * 100)}%)` : '');
        return `<div class="history-item"><strong>${s.equipment_type}</strong> · "${s.description.slice(0, 46)}"<br/><span>${status}</span></div>`;
      }).join('');
    }

    init();
  </script>
</body>
</html>
"""
