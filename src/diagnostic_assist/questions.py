"""Choosing the next question and updating the distribution with the answer.

The question is the yes/no feature with the highest expected information gain
over the current cause distribution:

    gain(f) = H(P) - [ P(yes) * H(P | yes) + P(no) * H(P | no) ]

P(f | c) comes from the neighbours confirmed with cause c (how often the
feature shows up in their texts), smoothed towards the feature's base rate
among all neighbours with a prior worth one case:

    P(f | c) = (present_c + r) / (seen_c + 1),   r = base rate of f

so one case never produces a hard 0 or 1. "Other", and causes that only come
from the prior, get r itself: the feature tells us nothing about them.

I first used Beta(1, 1), i.e. r = 0.5 everywhere. On the sample that made
"other" look different from every real cause for every feature, and all
questions scored about the same (0.01 to 0.03 bits). Smoothing to the base
rate keeps rare features (an error code) near zero for causes that never show
them, which is what makes them good questions.

Why not let an LLM pick the question: it is slower than the 3 s budget allows
on the fast path, and it cannot say how much a question is worth. The LLM is
used for wording and for the deeper explanation, not for the choice.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from .features import FEATURES, NO_START
from .models import OTHER_CAUSE, CauseLabel, Neighbour, Question

MIN_GAIN_BITS = 0.05  # below this a question costs the caller more than it helps


def entropy(distribution: Mapping[str, float]) -> float:
    return -sum(p * math.log2(p) for p in distribution.values() if p > 0)


def feature_likelihoods(
    neighbours: Sequence[Neighbour],
    labels: Mapping[str, CauseLabel],
    case_features: Mapping[str, frozenset[str]],
    feature_id: str,
) -> dict[str, float]:
    """P(feature present | cause), weighted by neighbour weight.

    The result always has an OTHER_CAUSE entry: the base rate, used for "other"
    and for any cause without its own neighbours.
    """
    present: dict[str, float] = defaultdict(float)
    seen: dict[str, float] = defaultdict(float)
    all_present = all_seen = 0.0
    for n in neighbours:
        label = labels.get(n.case_id)
        if label is None:
            continue
        has = feature_id in case_features.get(n.case_id, frozenset())
        all_seen += n.weight
        all_present += n.weight if has else 0.0
        if label.is_diagnostic:
            seen[label.cause_id] += n.weight
            present[label.cause_id] += n.weight if has else 0.0
    base_rate = (all_present + 0.5) / (all_seen + 1.0)
    likelihood = {c: (present[c] + base_rate) / (seen[c] + 1.0) for c in seen}
    likelihood[OTHER_CAUSE] = base_rate
    return likelihood


def update(distribution: Mapping[str, float], likelihood: Mapping[str, float], answer: bool) -> dict[str, float]:
    """Bayes update. Causes without their own data use the base rate (no information)."""
    default = likelihood.get(OTHER_CAUSE, 0.5)
    posterior = {}
    for c, p in distribution.items():
        lik = likelihood.get(c, default)
        posterior[c] = p * (lik if answer else 1.0 - lik)
    total = sum(posterior.values())
    return {c: v / total for c, v in posterior.items()} if total > 0 else dict(distribution)


def expected_gain(distribution: Mapping[str, float], likelihood: Mapping[str, float]) -> float:
    default = likelihood.get(OTHER_CAUSE, 0.5)
    p_yes = sum(p * likelihood.get(c, default) for c, p in distribution.items())
    p_no = 1.0 - p_yes
    after = 0.0
    if p_yes > 0:
        after += p_yes * entropy(update(distribution, likelihood, True))
    if p_no > 0:
        after += p_no * entropy(update(distribution, likelihood, False))
    return entropy(distribution) - after


def best_question(
    distribution: Mapping[str, float],
    neighbours: Sequence[Neighbour],
    labels: Mapping[str, CauseLabel],
    case_features: Mapping[str, frozenset[str]],
    already_known: Iterable[str],
    known_present: Iterable[str] = (),
) -> tuple[Question | None, dict[str, float]]:
    """The most useful unanswered, applicable question, and its likelihood table.

    already_known: features mentioned or answered (never asked again).
    known_present: features known to be TRUE (decide applicability).
    """
    known = set(already_known)
    machine_dead = NO_START in set(known_present)
    best: tuple[float, Question, dict[str, float]] | None = None
    for feature in FEATURES:
        if feature.feature_id in known or (machine_dead and feature.needs_running):
            continue
        likelihood = feature_likelihoods(neighbours, labels, case_features, feature.feature_id)
        if len(likelihood) < 2:  # only the base rate: no cause has its own data
            continue
        gain = expected_gain(distribution, likelihood)
        if gain < MIN_GAIN_BITS:
            continue
        score = gain / max(feature.ask_cost, 1e-6)
        if best is None or score > best[0]:
            q = Question(feature.feature_id, feature.question, round(gain, 3), feature.ask_cost)
            best = (score, q, likelihood)
    if best is None:
        return None, {}
    return best[1], best[2]


def likelihood_for(
    feature_id: str,
    neighbours: Sequence[Neighbour],
    labels: Mapping[str, CauseLabel],
    case_features: Mapping[str, frozenset[str]],
) -> dict[str, float]:
    return feature_likelihoods(neighbours, labels, case_features, feature_id)
