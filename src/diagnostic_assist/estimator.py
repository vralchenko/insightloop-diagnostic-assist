"""From neighbours to cause probabilities.

    P(cause c)  = (1 - P(other)) * (votes_c + alpha * prior_c) / (V + alpha)
    P(other)    = beta / (beta + V + alpha)

votes_c  sum of neighbour weights whose old case was CONFIRMED with cause c
V        sum of all such weights (how much real evidence we have)
prior_c  how common cause c is for this equipment type, shrunk towards the
         family when the type has few cases (most types have a few dozen)
alpha    how much the prior counts, in "neighbour units"
beta     how much room we keep for "a cause we have not seen in similar cases"

The prior counts as alpha units of evidence in P(other) too. Without that, a
case with no similar neighbours got P(other) = 1 and threw away what the family
history knows (seen on the sample for a CX-300 case, the only one of its type).

Why not a classifier: there are no labels to train one, many types have only a
few dozen cases, and new causes appear. Neighbour votes degrade gracefully and
every probability can be traced back to concrete old cases, which the
dispatcher can open.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .models import OTHER_CAUSE, Case, CauseCandidate, CauseLabel, Diagnosis, Neighbour


@dataclass(frozen=True)
class EstimatorConfig:
    # alpha = 1: the prior is worth one top-ranked neighbour. Enough to break
    # ties and to keep common causes on the list, not enough to outvote evidence.
    prior_strength: float = 1.0
    # m = 10: a type with 10 diagnosed cases trusts its own counts and the family
    # counts equally; with 100 cases its own counts dominate.
    type_shrinkage: float = 10.0
    # beta = 1: with no neighbours "other" gets 50% and the family prior the
    # rest; with one strong neighbour 33%; with ten good neighbours (about 4.8
    # units of evidence after the rank decay) about 15%.
    unknown_mass: float = 1.0
    # Confidence bands shown to the user. Tuned later on calibration data;
    # these are starting points, not results.
    low_top_probability: float = 0.35
    high_top_probability: float = 0.6
    min_effective_neighbours: float = 2.0
    max_candidates: int = 5


class CausePrior:
    """Cause frequencies per family and per type, from CONFIRMED cases only."""

    def __init__(self, cases: Iterable[Case], labels: Mapping[str, CauseLabel], type_shrinkage: float) -> None:
        self.m = type_shrinkage
        self.family_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.type_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for case in cases:
            label = labels.get(case.case_id)
            if label is None or not label.is_diagnostic:
                continue
            self.family_counts[case.equipment_family][label.cause_id] += 1
            self.type_counts[case.equipment_type][label.cause_id] += 1

    def causes(self, family: str) -> list[str]:
        return list(self.family_counts.get(family, {}))

    def probability(self, cause_id: str, family: str, equipment_type: str) -> float:
        fam = self.family_counts.get(family, Counter())
        fam_total = sum(fam.values())
        if fam_total == 0:
            return 0.0
        p_family = fam[cause_id] / fam_total
        typ = self.type_counts.get(equipment_type, Counter())
        typ_total = sum(typ.values())
        return (typ[cause_id] + self.m * p_family) / (typ_total + self.m)


def estimate(
    neighbours: Sequence[Neighbour],
    labels: Mapping[str, CauseLabel],
    cases: Mapping[str, Case],
    prior: CausePrior,
    equipment_family: str,
    equipment_type: str,
    config: EstimatorConfig = EstimatorConfig(),
) -> tuple[dict[str, float], Diagnosis]:
    """Returns the full distribution (for the question step) and the view for the user."""
    votes: dict[str, float] = defaultdict(float)
    evidence: dict[str, list[tuple[float, str]]] = defaultdict(list)
    no_cause_weight = 0.0
    weights: list[float] = []

    for n in neighbours:
        label = labels.get(n.case_id)
        if label is None:
            continue
        if label.is_diagnostic:
            votes[label.cause_id] += n.weight
            evidence[label.cause_id].append((n.weight, n.case_id))
            weights.append(n.weight)
        else:
            no_cause_weight += n.weight

    total_votes = sum(votes.values())
    candidate_causes = set(votes) | set(prior.causes(equipment_family))
    p_other = config.unknown_mass / (config.unknown_mass + total_votes + config.prior_strength)

    raw = {
        c: votes.get(c, 0.0) + config.prior_strength * prior.probability(c, equipment_family, equipment_type)
        for c in candidate_causes
    }
    raw_total = sum(raw.values())
    distribution = {c: (1 - p_other) * v / raw_total for c, v in raw.items()} if raw_total > 0 else {}
    distribution[OTHER_CAUSE] = p_other if raw_total > 0 else 1.0

    effective = (sum(weights) ** 2 / sum(w * w for w in weights)) if weights else 0.0
    all_weight = total_votes + no_cause_weight
    used_fallback = any(n.cross_family for n in neighbours)
    diagnosis = make_diagnosis(
        distribution,
        evidence={c: [cid for _, cid in sorted(ev, reverse=True)] for c, ev in evidence.items()},
        cases=cases,
        no_confirmed_cause_share=(no_cause_weight / all_weight) if all_weight else 0.0,
        effective_neighbours=effective,
        config=config,
        used_family_fallback=used_fallback,
    )
    return distribution, diagnosis


def make_diagnosis(
    distribution: Mapping[str, float],
    evidence: Mapping[str, Sequence[str]],
    cases: Mapping[str, Case],
    no_confirmed_cause_share: float,
    effective_neighbours: float,
    config: EstimatorConfig,
    used_family_fallback: bool = False,
) -> Diagnosis:
    known = sorted(((p, c) for c, p in distribution.items() if c != OTHER_CAUSE), reverse=True)
    shown = known[: config.max_candidates]
    # Whatever we do not show is folded into "other", so the list still sums to 1.
    hidden = sum(p for p, _ in known[config.max_candidates :])
    candidates = [
        CauseCandidate(c, p, tuple(evidence.get(c, ())), _parts_share(evidence.get(c, ()), cases))
        for p, c in shown
    ]
    candidates.append(CauseCandidate(OTHER_CAUSE, distribution.get(OTHER_CAUSE, 0.0) + hidden, (), ()))

    recommended_parts = _aggregate_parts(distribution, evidence, cases)

    top = shown[0][0] if shown else 0.0
    if top < config.low_top_probability or effective_neighbours < config.min_effective_neighbours:
        confidence = "low"
    elif top >= config.high_top_probability:
        confidence = "high"
    else:
        confidence = "medium"
    return Diagnosis(
        tuple(candidates),
        no_confirmed_cause_share,
        effective_neighbours,
        confidence,
        recommended_parts=recommended_parts,
        used_family_fallback=used_family_fallback,
    )


def _aggregate_parts(
    distribution: Mapping[str, float],
    evidence: Mapping[str, Sequence[str]],
    cases: Mapping[str, Case],
) -> tuple[tuple[str, float], ...]:
    """Expected probability each part is needed: sum_c P(c) * P(part | c)."""
    part_probs: dict[str, float] = defaultdict(float)
    for cause_id, prob in distribution.items():
        if cause_id == OTHER_CAUSE or prob <= 0:
            continue
        for part, share in _parts_share(evidence.get(cause_id, ()), cases):
            part_probs[part] += prob * share
    return tuple(sorted(part_probs.items(), key=lambda kv: (-kv[1], kv[0])))


def _parts_share(case_ids: Sequence[str], cases: Mapping[str, Case]) -> tuple[tuple[str, float], ...]:
    """Which parts were used in the supporting cases, as a share of those cases."""
    if not case_ids:
        return ()
    counts: Counter[str] = Counter()
    for cid in case_ids:
        counts.update(set(cases[cid].parts_replaced))
    return tuple((part, n / len(case_ids)) for part, n in counts.most_common())
