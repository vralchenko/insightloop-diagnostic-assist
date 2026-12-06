"""Finding similar closed cases.

Two channels, fused by rank:
- BM25 over the customer descriptions: exact tokens matter here (error codes,
  part words, "cylinder 1").
- Dense multilingual embeddings: paraphrases and other languages
  ("startet nicht" vs "won't start").

We match the NEW case's description against OLD customer descriptions only. At
dispatch time nobody has technician notes yet, so matching on notes would
compare two different kinds of text. Notes and resolutions are used later, to
label what the old case's cause was.

In production the BM25 index and the vector index live in memory inside the
query service (100k short texts are small) and are rebuilt from the case store.
Here they are built from a list of cases.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .models import Case, Neighbour
from .text import canonical_codes, normalize, tokenize


class Bm25Index:
    """Plain Okapi BM25. Same parameters as in my earlier retail evaluation."""

    def __init__(self, docs: dict[str, list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_len = {doc_id: len(tokens) for doc_id, tokens in docs.items()}
        self.avg_len = (sum(self.doc_len.values()) / len(docs)) if docs else 0.0
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        for doc_id, tokens in docs.items():
            for term, tf in Counter(tokens).items():
                self.postings[term][doc_id] = tf
        n = len(docs)
        self.idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for term, p in self.postings.items()
        }

    def search(self, query_tokens: Iterable[str], allowed: set[str] | None = None) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for term in set(query_tokens):
            for doc_id, tf in self.postings.get(term, {}).items():
                if allowed is not None and doc_id not in allowed:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avg_len)
                scores[doc_id] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class TextEncoder(Protocol):
    """Anything that maps texts to L2-normalised vectors."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEncoder:
    """Local multilingual encoder (BAAI/bge-m3 by default).

    Production uses an embedding endpoint (Bedrock or a small GPU-free
    container with the same model) so query and corpus vectors come from
    exactly one model version. Changing the model means re-embedding all
    cases; the model name is stored with every vector for that reason.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True, batch_size=64)
        return [list(map(float, v)) for v in vectors]


class DenseIndex:
    """Brute-force cosine search. Fine for the sample.

    For 100k x 1024 floats (about 400 MB) the real service uses an HNSW index
    (hnswlib or FAISS) in memory; exact search is still only ~100M multiply-adds
    per query with numpy, so brute force is the fallback, not a problem.
    """

    def __init__(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        self.ids = list(ids)
        self.vectors = [list(v) for v in vectors]

    def search(self, query_vector: Sequence[float], allowed: set[str] | None = None) -> list[tuple[str, float]]:
        scored = [
            (doc_id, sum(a * b for a, b in zip(query_vector, vec)))
            for doc_id, vec in zip(self.ids, self.vectors)
            if allowed is None or doc_id in allowed
        ]
        return sorted(scored, key=lambda kv: (-kv[1], kv[0]))


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score = sum over channels of 1 / (k + rank)."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 50
    rrf_k: int = 60
    # A neighbour must be really similar, otherwise every case of the family
    # votes. On the sample, bge-m3 gives 0.67-0.81 for pairs with the same
    # cause and 0.38-0.55 for unrelated pairs of short texts, so 0.6 sits in
    # the gap. My earlier retail eval used 0.5 for product names; short
    # symptom texts need a higher floor. To be re-measured on real data.
    min_cosine: float = 0.6
    # Evidence weight decays with fused rank: weight = exp(-rank / decay).
    # With 5, rank 0 counts 1.0, rank 5 counts 0.37, rank 15 counts 0.05.
    # RRF scores themselves are too flat (1/61 vs 1/75) to use as weights.
    rank_decay: float = 5.0
    # When a brand-new family has no history yet, fall back to all families at
    # reduced evidence weight so "other" stays cautious.
    fallback_weight_factor: float = 0.5


class HybridRetriever:
    def __init__(
        self,
        cases: Sequence[Case],
        encoder: TextEncoder | None = None,
        config: RetrievalConfig = RetrievalConfig(),
    ) -> None:
        self.config = config
        self.encoder = encoder
        self.cases = {c.case_id: c for c in cases}
        self.by_family: dict[str, set[str]] = defaultdict(set)
        for c in cases:
            self.by_family[c.equipment_family].add(c.case_id)
        # "CX-450" looks like an error code to the code pattern. A shared model
        # name must not count as shared evidence, so model names are excluded.
        self.model_tokens = {code for c in cases for code in canonical_codes(c.equipment_type)}
        self.bm25 = Bm25Index({c.case_id: tokenize(c.customer_description) for c in cases})
        self.dense: DenseIndex | None = None
        if encoder is not None:
            ids = [c.case_id for c in cases]
            vectors = encoder.encode([normalize(c.customer_description) for c in cases])
            self.dense = DenseIndex(ids, vectors)

    def search(self, description: str, equipment_family: str, exclude: Iterable[str] = ()) -> list[Neighbour]:
        excluded = set(exclude)
        family_cases = set(self.by_family.get(equipment_family, set())) - excluded
        cross_family = False
        if family_cases:
            allowed = family_cases
        else:
            allowed = set(self.cases) - excluded
            cross_family = bool(allowed)
        if not allowed:
            return []

        lexical = dict(self.bm25.search(tokenize(description), allowed))
        dense: dict[str, float] = {}
        if self.dense is not None and self.encoder is not None:
            query_vector = self.encoder.encode([normalize(description)])[0]
            dense = dict(self.dense.search(query_vector, allowed))

        relevant = [doc_id for doc_id in sorted(allowed) if self._is_relevant(doc_id, description, lexical, dense)]
        # Ties are broken by case id so the same query always gives the same answer.
        rankings = [sorted((d for d in relevant if d in lexical), key=lambda d: (-lexical[d], d))]
        if dense:
            rankings.append(sorted(relevant, key=lambda d: (-dense[d], d)))
        fused = rrf_fuse(rankings, k=self.config.rrf_k)[: self.config.top_k]

        weight_scale = self.config.fallback_weight_factor if cross_family else 1.0
        return [
            Neighbour(
                case_id=doc_id,
                rank=rank,
                lexical_score=lexical.get(doc_id, 0.0),
                dense_score=dense.get(doc_id),
                weight=weight_scale * math.exp(-rank / self.config.rank_decay),
                cross_family=cross_family,
            )
            for rank, (doc_id, _) in enumerate(fused)
        ]

    def _is_relevant(self, doc_id: str, description: str, lexical: dict[str, float], dense: dict[str, float]) -> bool:
        """Who is allowed to vote.

        Without a dense channel: any shared BM25 term.
        With one: the cosine floor decides. A shared word alone is not enough:
        on the sample, "Maschine startet nicht, keine Anzeige am Display" shares
        only "display" with two compressor-valve cases, and BM25 ranked them
        first. The exception is a shared error code, which is strong evidence
        in any language even when the rest of the text differs.
        """
        if not dense:
            return lexical.get(doc_id, 0.0) > 0.0
        if dense.get(doc_id, -1.0) >= self.config.min_cosine:
            return True
        shared_codes = set(canonical_codes(description)) & set(
            canonical_codes(self.cases[doc_id].customer_description)
        )
        return bool(shared_codes - self.model_tokens)
