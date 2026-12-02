# 2. Design note

## The hard parts, as I see them

1. **There is no answer key.** Nobody labelled causes. Parts are the best signal, but they are inconsistent (VALVEPLATE-CX and REED-CX are the same failure; UNIT-CX450 means "swapped the whole thing, cause unknown"), and some real causes need no part at all (ground strap retorqued, intake screen cleaned, condensate drain cleared: 3 of the 18 confirmed causes in the sample).
2. **Look-alike symptoms, different causes.** "Dead machine" in the sample is a contactor twice, a ground strap, a battery, an alternator and once no fault at all. Similarity alone cannot pick one; the system has to ask.
3. **Thin and uneven data.** Many equipment types have a few dozen cases. Probabilities must not pretend to know more than that.
4. **Two kinds of text.** At dispatch time there is only the customer's description. The technician notes, which hold the real information, exist only for old cases.
5. **Languages and codes.** DE, EN, FR, IT, sometimes mixed; error codes written as "E-207", "E207", "err 207".

Everything below is a decision about one of these.

## Pipeline

**Offline, per closed case (batch for the first 100k, then streaming):**
normalise text → label the outcome and cause (LLM) → extract symptom features (same LLM call) → embed the customer description → store → assign the cause to the per-family cause catalog.

**Online, per new case (fast path, budget 3 s p95):**
embed the description → hybrid search inside the equipment family → neighbour votes → cause probabilities → best next question → (answers update the probabilities) → stop.

**Online, deep path (may take longer):** an LLM writes a short explanation and a technician checklist from the top causes and their evidence cases, streamed after the first answer.

## Algorithms, and why over the obvious alternatives

**Retrieval: BM25 + multilingual embeddings (bge-m3), fused with reciprocal rank fusion (k = 60), top 50, inside the equipment family.**
- Dense alone misses exact tokens that matter: error codes, part words, "cylinder 1". BM25 alone cannot match "startet nicht" to "won't start". In my previous project (1,477 real retail requests, product search) BM25 alone reached 82.5% recall@1, bge-m3 alone 77%, RRF kept 82.5% at rank 1 and lifted recall@5 to 94%.
- On this sample, BM25 alone put two compressor-valve cases first for a German "dead machine" call, only because they share the word "display". So a neighbour must pass a cosine floor (0.6) to vote; a shared error code is the only lexical match that counts on its own. The 0.6 is read off the sample: related pairs scored 0.67 to 0.81, unrelated pairs 0.38 to 0.55. It must be re-measured on real data.
- Why RRF and not a learned re-ranker: no labels to train one yet. Why not a cross-encoder re-ranker: in a previous project (multilingual FAQ bot, 216-question test set) adding one dropped top-3 accuracy from 92% to 77%, so I would only add it after it wins on our own test set.
- Match the new description against old **customer descriptions**, not technician notes: same kind of text on both sides.
- Evidence weight decays with rank, `exp(-rank / 5)`: rank 0 counts 1.0, rank 5 counts 0.37, rank 15 counts 0.05. RRF scores themselves are too flat to use as weights (1/61 vs 1/75).

**Cause labels: LLM extraction + clustering, not parts alone and not topic models.**
- One small-model call per closed case (Haiku class on Bedrock, temperature 0) returns outcome (confirmed / no fault found / unit swap / non-technical / open), component, failure mode and the words in the notes that support it. Output that is not valid JSON, or "evidence" that does not occur in the notes, becomes UNLABELLED: counted, never guessed.
- Component + failure mode strings are embedded and clustered per family (agglomerative, cosine threshold) into cause ids. A service expert reviews the top clusters per family once. New cases join the nearest cluster; cases far from all clusters go to a weekly "new cause?" list.
- Parts alone would merge "contactor" with nothing for the part-less repairs and split one valve failure into two causes. Topic models on free text are unstable between runs and produce clusters nobody can name.
- Cases with no confirmed cause are kept as their own outcome types. They never vote for a cause, but their share is shown ("23% of similar cases: no fault found") because that is useful to a dispatcher.

**Probabilities: neighbour votes with a hierarchical Dirichlet prior and an explicit "other" bucket.**

    P(cause c) = (1 - P(other)) * (votes_c + alpha * prior_c) / (V + alpha)
    P(other)   = beta / (beta + V + alpha)

`V` is the total weight of confirming neighbours. `prior_c` is the cause frequency for the equipment type, shrunk towards the family frequency with strength m = 10 (a type with 10 diagnosed cases trusts itself and the family equally). alpha = 1 and beta = 1: with no neighbours, "other" gets 50% and the family history the rest; with about ten good neighbours, "other" falls to around 17%.
- Why not a classifier: no labels to train it, a long tail of types, new causes appear. Votes degrade gracefully and every probability traces back to cases the dispatcher can open.
- Why not ask an LLM for the probabilities: they are not calibrated, they cannot be traced, and the call does not fit the 3-second budget reliably.
- Calibration is a separate, later step (temperature on held-out data, see "How we know it works").

**Next question: expected information gain over yes/no symptom features.**
`P(feature | cause)` comes from the neighbours with that cause, smoothed towards the feature's base rate with a prior worth one case. The question with the highest expected entropy reduction is asked if it is worth at least 0.05 bits; the answer is a Bayes update. Features the customer already mentioned are not asked and not applied again (retrieval used that text already). An LLM is used to word questions, not to choose them: it cannot tell how much a question is worth.

## Data structures

One stored case (Postgres, JSONB for the free text; vectors alongside):

```json
{
  "case_id": "C-48211",
  "equipment_family": "Air Compressor CX",
  "equipment_type": "CX-450",
  "created_at": "2026-01-14T08:22:00Z",
  "language": "en",
  "customer_description": "Unit won't start at all. No lights on the control panel.",
  "technician_notes": "No power to panel. Main contactor coil open. ...",
  "parts_replaced": ["CONTACTOR-M1"],
  "resolution_text": "Replaced main contactor.",
  "derived": {
    "outcome": "confirmed",
    "cause_id": "cx/electrical/main-contactor",
    "component": "main contactor", "failure_mode": "coil open",
    "label_source": "llm:haiku:2026-03-01", "label_evidence": "Main contactor coil open",
    "symptom_features": ["panel_dark"],
    "embedding_model": "bge-m3", "embedding": [1024 floats],
    "labelled_at": "2026-03-01T02:10:00Z"
  }
}
```

The cause catalog is a small table per family: `cause_id, title, typical_parts, example_case_ids, reviewed_by, reviewed_at`.

**Matching a new case against 100k.** The query service keeps, per equipment family, a BM25 inverted index over the customer descriptions and an HNSW vector index (hnswlib) over their embeddings, all in memory: 100k x 1024 float32 is about 410 MB. A query filters by family, takes the top 50 from each channel, fuses them, and does the arithmetic above over at most 50 neighbours. Locally, on the sample with bge-m3 on a laptop, one full fast-path call takes about 20 ms; in production the embedding call (100 to 300 ms) dominates.

## Processing

**Initial load of 100k.** Export to S3, then two batch jobs (AWS Batch or Step Functions with a Map state): embeddings (a few minutes on one GPU instance, or a Bedrock embedding model), and LLM labelling with Bedrock batch inference (100k calls of roughly 700 input and 60 output tokens: in the order of 100 USD at Haiku-class prices, to be checked against current pricing). Then the clustering job per family and one expert review session per big family.

**About 500 a day.** A "case closed" event goes to SQS. A Lambda labels, extracts features and embeds the case and writes it to Postgres. The query service loads the delta every 15 minutes and does a full rebuild nightly (rebuilding 100k in memory takes well under a minute). Weekly: re-cluster the "new cause?" candidates.

## Failure modes, and how I would notice

| What breaks | How it shows |
|---|---|
| LLM labeller drifts or produces nonsense | daily UNLABELLED share; weekly review of 50 random labels; agreement between label and parts_replaced (a "contactor" label with a battery part is suspicious) |
| Embedding model changed on one side | model name stored with every vector; the service refuses to start on a mismatch |
| Retrieval returns weak neighbours | distribution of the top-1 cosine per query; share of queries with fewer than 2 effective neighbours |
| New equipment type or family | family with no index: fall back to all families at lower weight, alert |
| Probabilities over-confident | weekly reliability check on newly closed cases: of the causes shown at 60 to 70%, about that share must be right |
| A cause that does not exist in the catalog | share of closed cases whose real cause was not in the list (the "other" outcome), per family |
| Latency | p95 of the fast path and of the embedding call, per region |

## Stack, and where it would hurt

- **Query service:** Python (FastAPI) on ECS Fargate, indexes in memory, 2 tasks behind an ALB. Simple and cheap at 100k; no extra database to run. It hurts at millions of cases or many tenants with separate data: memory per task grows and rebuilds get slow. Then the move is to OpenSearch (it has BM25 and k-NN in one engine), at a much higher fixed cost.
- **Store:** Aurora PostgreSQL (case records, catalog, audit of every session). S3 for raw exports and model artefacts.
- **Embeddings:** bge-m3, either through a Bedrock embedding endpoint or a small container. One model version for query and corpus, always.
- **LLM:** Bedrock, a Haiku-class model for offline labelling, a Sonnet-class model for the deep-path explanation. Data stays in the AWS region.
- **Pipelines:** SQS + Lambda for the daily flow, AWS Batch / Step Functions for backfills and re-clustering. Infrastructure as code (CDK).
- **Frontend:** a React panel embedded in the dispatcher's existing field-service UI, not a separate app. Dispatchers will not switch windows during a call.

## What this costs, honestly

- The cause catalog depends on an LLM step and one round of expert review per family. If the expert review does not happen, quality is unknown.
- "Not mentioned" is treated as "no" when learning which symptoms go with which cause. That biases the question step and is the first thing I would measure.
- Matching only within the family means a brand-new family starts with nothing but the fallback.
- The in-memory design is the cheapest option now and the first thing to replace at 10x scale.
