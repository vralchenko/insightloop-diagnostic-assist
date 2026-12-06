"""Lightweight SQLite persistence for embedding vectors and diagnostic sessions.

Replaces recomputing embeddings on every restart and keeps an audit trail of
dispatcher sessions (answers, probabilities, dispatched cause/parts). Zero
external dependencies: uses Python's built-in sqlite3.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .causes import cause_title
from .models import OTHER_CAUSE
from .retrieval import TextEncoder
from .service import SessionState


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def serialize_state(state: SessionState) -> dict[str, Any]:
    """Convert an immutable SessionState into a JSON-serializable dict."""
    d = state.diagnosis
    return {
        "description": state.description,
        "equipment_family": state.equipment_family,
        "equipment_type": state.equipment_type,
        "known_features": sorted(state.known_features),
        "present_features": sorted(state.present_features),
        "answers": [{"feature_id": fid, "answer": ans} for fid, ans in state.answers],
        "finished": state.finished,
        "stop_reason": state.stop_reason,
        "next_question": (
            {
                "feature_id": state.next_question.feature_id,
                "text": state.next_question.text,
                "expected_gain_bits": state.next_question.expected_gain_bits,
                "ask_cost": state.next_question.ask_cost,
            }
            if state.next_question is not None
            else None
        ),
        "diagnosis": {
            "confidence": d.confidence,
            "effective_neighbours": round(d.effective_neighbours, 2),
            "no_confirmed_cause_share": round(d.no_confirmed_cause_share, 4),
            "used_family_fallback": d.used_family_fallback,
            "candidates": [
                {
                    "cause_id": c.cause_id,
                    "title": (
                        "Something else (not seen in similar cases)"
                        if c.cause_id == OTHER_CAUSE
                        else cause_title(c.cause_id)
                    ),
                    "probability": round(c.probability, 4),
                    "evidence": list(c.evidence),
                    "parts": [{"part_id": p, "share": round(s, 4)} for p, s in c.parts],
                }
                for c in d.candidates
            ],
            "recommended_parts": [
                {"part_id": p, "probability": round(prob, 4)} for p, prob in d.recommended_parts
            ],
        },
        "neighbours": [
            {
                "case_id": n.case_id,
                "rank": n.rank,
                "lexical_score": round(n.lexical_score, 4),
                "dense_score": round(n.dense_score, 4) if n.dense_score is not None else None,
                "weight": round(n.weight, 4),
                "cross_family": n.cross_family,
            }
            for n in state.neighbours
        ],
    }


class SqliteEmbeddingCache:
    """Caches normalized vectors in SQLite keyed by (model_name, sha256(text))."""

    def __init__(
        self,
        inner: TextEncoder,
        db_path: str | Path,
        model_name: str | None = None,
    ) -> None:
        self.inner = inner
        self.model_name = model_name or getattr(inner, "model_name", type(inner).__name__)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    model_name TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (model_name, text_hash)
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def cached_models(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT DISTINCT model_name FROM embeddings").fetchall()
        return {r[0] for r in rows}

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        hashes = [self._hash(t) for t in texts]
        found: dict[str, list[float]] = {}
        with self._lock:
            for h in set(hashes):
                row = self._conn.execute(
                    "SELECT vector_json FROM embeddings WHERE model_name = ? AND text_hash = ?",
                    (self.model_name, h),
                ).fetchone()
                if row is not None:
                    found[h] = json.loads(row[0])

        missing_pairs = [(t, h) for t, h in zip(texts, hashes) if h not in found]
        if missing_pairs:
            unique_missing: list[tuple[str, str]] = []
            seen_h: set[str] = set()
            for t, h in missing_pairs:
                if h not in seen_h:
                    seen_h.add(h)
                    unique_missing.append((t, h))
            vectors = self.inner.encode([t for t, _ in unique_missing])
            now = _utc_now()
            with self._lock:
                for (_, h), vec in zip(unique_missing, vectors):
                    found[h] = vec
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO embeddings (model_name, text_hash, vector_json, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (self.model_name, h, json.dumps(vec), now),
                    )
                self._conn.commit()

        return [found[h] for h in hashes]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class SessionStore:
    """Audit store for diagnostic sessions in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    equipment_family TEXT NOT NULL,
                    equipment_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    dispatched_cause_id TEXT,
                    dispatched_parts_json TEXT,
                    explanation_text TEXT
                )
                """
            )
            self._conn.commit()

    def save_session(self, session_id: str, state: SessionState) -> dict[str, Any]:
        now = _utc_now()
        payload = serialize_state(state)
        state_json = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            existing = self._conn.execute(
                "SELECT created_at FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            created_at = existing["created_at"] if existing is not None else now
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, created_at, updated_at, equipment_family,
                    equipment_type, description, state_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    equipment_family = excluded.equipment_family,
                    equipment_type = excluded.equipment_type,
                    description = excluded.description,
                    state_json = excluded.state_json
                """,
                (
                    session_id,
                    created_at,
                    now,
                    state.equipment_family,
                    state.equipment_type,
                    state.description,
                    state_json,
                ),
            )
            self._conn.commit()
        return self.get_session(session_id)  # type: ignore[return-value]

    def save_explanation(self, session_id: str, explanation: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET explanation_text = ?, updated_at = ? WHERE session_id = ?",
                (explanation, _utc_now(), session_id),
            )
            self._conn.commit()

    def record_dispatch(self, session_id: str, cause_id: str, parts: Sequence[str]) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sessions
                SET dispatched_cause_id = ?, dispatched_parts_json = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (cause_id, json.dumps(list(parts)), _utc_now(), session_id),
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "equipment_family": row["equipment_family"],
            "equipment_type": row["equipment_type"],
            "description": row["description"],
            "state": json.loads(row["state_json"]),
            "dispatched_cause_id": row["dispatched_cause_id"],
            "dispatched_parts": (
                json.loads(row["dispatched_parts_json"]) if row["dispatched_parts_json"] else None
            ),
            "explanation_text": row["explanation_text"],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
