"""Observable symptoms a dispatcher can ask about on the phone.

A feature is a yes/no fact about the machine ("panel is dark", "error E207").
We read features from the customer description AND the technician notes of old
cases (notes often say what the customer never mentioned), and from the
description of the new case.

Known cost: "not mentioned" is treated as "no". A customer who did not mention
the panel may still have a dark panel. Smoothing in questions.py keeps this
from becoming a hard zero, but it biases P(feature | cause) downwards.

Production: the feature lexicon is not hand-written. The same offline LLM pass
that labels causes also extracts symptom attributes per case into a small
per-family vocabulary, and question wording is reviewed once per feature.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Case
from .text import normalize


@dataclass(frozen=True)
class Feature:
    feature_id: str
    question: str
    patterns: tuple[re.Pattern[str], ...]

    def present_in(self, normalized_text: str) -> bool:
        return any(p.search(normalized_text) for p in self.patterns)


def _f(feature_id: str, question: str, *patterns: str) -> Feature:
    return Feature(feature_id, question, tuple(re.compile(p) for p in patterns))


FEATURES: tuple[Feature, ...] = (
    _f(
        "panel_dark",
        "Is the control panel completely dark, no lights at all?",
        r"no lights", r"dead panel", r"keine anzeige", r"no power to (the )?panel",
        r"kein strom am bedienfeld", r"(will not|won't|wont) power up", r"dead on arrival",
    ),
    _f(
        "battery_flat",
        "Is the battery flat, for example no horn and no lights anywhere on the machine?",
        r"battery (is )?(flat|dead)", r"batterie (ist )?leer", r"batterie (a plat|dechargee)", r"batteria scarica",
    ),
    _f(
        "battery_flat_before",
        "Has the battery gone flat before, in the last weeks?",
        r"dead again", r"flat again", r"third time", r"wieder leer", r"encore a plat",
    ),
    _f(
        "cold_start",
        "Does it mainly fail when the machine is cold, for example in the morning?",
        r"\bcold\b", r"\bkalt", r"\bfroid", r"\bfredd",
    ),
    _f(
        "code_e207",
        "Does the panel show error E-207, even only briefly?",
        r"\be207\b",
    ),
    _f(
        "knocking",
        "Is there a knocking or rattling noise from the compressor?",
        r"knock", r"rattl", r"klopf", r"metallic", r"rumore metallico", r"cogne",
    ),
    _f(
        "worse_under_load",
        "Does it get worse under load?",
        r"under load", r"high load", r"unter last", r"sotto carico", r"sous charge",
    ),
    _f(
        "overheating",
        "Is the machine running hot or stopping on temperature?",
        r"overheat", r"surriscald", r"ueberhitz", r"surchauff", r"discharge temp",
    ),
    _f(
        "water_under_pressure",
        "Is the water spraying or running under pressure, not just a slow drip?",
        r"spraying", r"under pressure", r"spritzt", r"gicle",
    ),
    _f(
        "visible_corrosion",
        "Can you see corrosion on cable connections or pipe fittings?",
        r"corro", r"korrod", r"rost",
    ),
)
FEATURES_BY_ID = {f.feature_id: f for f in FEATURES}


def features_of_text(text: str) -> frozenset[str]:
    normalized = normalize(text)
    return frozenset(f.feature_id for f in FEATURES if f.present_in(normalized))


def features_of_case(case: Case) -> frozenset[str]:
    """Everything known about an OLD case: description plus technician notes."""
    return features_of_text(f"{case.customer_description} {case.technician_notes}")
