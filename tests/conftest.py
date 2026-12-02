"""Shared fixtures.

FakeEncoder stands in for bge-m3 so the tests are fast and offline. It maps a
few words in four languages to the same "concept" dimension, which is the one
property of a multilingual encoder the code relies on.
"""

from __future__ import annotations

import math

import pytest

from diagnostic_assist.causes import RuleBasedLabeler
from diagnostic_assist.data import load_cases
from diagnostic_assist.text import fold

CONCEPTS = {
    "start": ("start", "startet", "demarre", "parte", "power up", "dead", "crank"),
    "panel": ("panel", "display", "anzeige", "ecran", "lights"),
    "leak": ("leak", "drip", "spraying", "fuite", "leck", "perdita", "water"),
    "noise": ("knock", "rattl", "klopf", "rumore", "noise"),
    "heat": ("overheat", "surriscald", "ueberhitz", "hot"),
    "battery": ("battery", "batterie", "batteria"),
}


class FakeEncoder:
    def encode(self, texts):
        out = []
        for text in texts:
            t = fold(text)
            v = [float(sum(t.count(w) for w in words)) for words in CONCEPTS.values()]
            v.append(0.1)  # never a zero vector
            norm = math.sqrt(sum(x * x for x in v))
            out.append([x / norm for x in v])
        return out


@pytest.fixture(scope="session")
def cases():
    return load_cases()


@pytest.fixture(scope="session")
def labeler():
    return RuleBasedLabeler()


@pytest.fixture(scope="session")
def encoder():
    return FakeEncoder()
