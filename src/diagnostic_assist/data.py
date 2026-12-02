"""Loading cases. In production this reads from the case store (Postgres), not a file."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .models import Case

DEFAULT_SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_cases.json"


def parse_case(raw: dict) -> Case:
    return Case(
        case_id=raw["case_id"],
        equipment_family=raw["equipment_family"],
        equipment_type=raw["equipment_type"],
        created_at=datetime.fromisoformat(raw["created_at"].replace("Z", "+00:00")),
        language=raw.get("language") or "unknown",
        customer_description=raw.get("customer_description") or "",
        technician_notes=raw.get("technician_notes") or "",
        parts_replaced=tuple(raw.get("parts_replaced") or ()),
        resolution_text=raw.get("resolution_text"),
    )


def load_cases(path: Path = DEFAULT_SAMPLE) -> list[Case]:
    with Path(path).open(encoding="utf-8") as f:
        return [parse_case(r) for r in json.load(f)]
