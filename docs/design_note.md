# 2. Design note

## The hard parts

1. No labels. Parts are the best signal, but VALVEPLATE-CX and REED-CX are the same failure, UNIT-CX450 means "whole unit swapped, cause unknown", and 3 of the 18 confirmed causes in the sample needed no part at all.
2. Look-alike symptoms. In the sample, "the machine is dead" was a contactor twice, a ground strap, a battery, an alternator, and once no fault. Similarity alone cannot choose; the system has to ask.
3. Thin data. Many types have a few dozen cases, so the probabilities must stay modest.
4. Two kinds of text. At dispatch there is only the customer's description. Technician notes exist only for old cases.
5. Languages and codes: DE, EN, FR, IT, sometimes mixed; "E-207", "E207" and "err 207" are one code.

## Pipeline

Offline, per closed case: normalise text, label outcome and cause with an LLM, extract symptom features in the same call, embed the customer description, store, assign the cause to the family's cause catalog.

Online fast path (3 s p95): embed the new description, search similar cases inside the family, turn their votes into probabilities, choose the next question, update on each answer, stop.

Online deep path (slower, streamed): an LLM writes a short explanation and a technician checklist from the top causes and their cases.

## Algorithms

### Similar cases

BM25 plus bge-m3 embeddings, reciprocal rank fusion (k = 60), top 50, inside the equipment family. Embeddings alone miss exact tokens like error codes and part words. BM25 alone cannot match "startet nicht" to "won't start". On 1,477 real retail requests (product search, my previous project) BM25 reached 82.5% recall@1, bge-m3 77%, and the fusion kept 82.5% at rank 1 while lifting recall@5 to 94%.

On this sample, BM25 alone put two compressor-valve cases first for a German "dead machine" call because they share the word "display". So a case votes only if its cosine is at least 0.6, or if it shares an error code. On the sample, pairs with the same cause scored 0.67 to 0.81 and unrelated pairs 0.38 to 0.55. The 0.6 has to be measured again on real data.

The new description is matched against old customer descriptions, so the same kind of text is on both sides. Evidence weight falls with rank, exp(-rank / 5): rank 0 counts 1.0, rank 5 counts 0.37, rank 15 counts 0.05. Fused scores are too flat to use as weights (1/61 against 1/75).

No re-ranker for now. There are no labels to train one, and in an earlier project (a multilingual FAQ bot, 216 test questions) an off-the-shelf cross-encoder dropped top-3 accuracy from 92% to 77%. It goes in once it wins on our own test set.

### Cause labels

An LLM per case, then clustering. A small model (Haiku class on Bedrock, temperature 0) reads notes, resolution and parts and returns the outcome (confirmed, no fault found, unit swap, non-technical, open), the component, the failure mode, and the words in the notes that support them. Invalid output, or "evidence" that is not in the notes, becomes UNLABELLED and is counted. Component and failure-mode strings are embedded and clustered per family into cause ids, and a service expert reviews the top clusters once. New cases join the nearest cluster; outliers go to a weekly "new cause?" list. Parts alone miss repairs without parts and split one failure into two causes. Topic models change between runs and give clusters nobody can name.

Cases without a confirmed cause never vote, but their share is shown to the dispatcher ("23% of similar cases: no fault found").

### Probabilities

Neighbour votes, a prior, and an "other" bucket:

    P(cause c) = (1 - P(other)) * (votes_c + alpha * prior_c) / (V + alpha)
    P(other)   = beta / (beta + V + alpha)

V is the total weight of the confirmed neighbours. prior_c is the cause frequency for the equipment type, pulled towards the family frequency with strength m = 10: a type with 10 diagnosed cases trusts itself and its family equally. With alpha = 1 and beta = 1, a case with no neighbours gets 50% "other" and the family history the rest; with ten good neighbours (about 4.8 units of evidence after the rank decay), "other" drops to about 15%.

A classifier needs labels we do not have, struggles with the long tail, and cannot handle new causes. An LLM's probabilities are not calibrated or traceable, and the call does not fit 3 seconds reliably. Votes can be traced to cases the dispatcher can open. Calibration comes later, on held-out data.

### Next question

Chosen by expected information gain. P(feature | cause) comes from the neighbours with that cause, smoothed towards the feature's base rate. The question that removes the most uncertainty is asked if it is worth at least 0.05 bits; the answer is a Bayes update. Features the customer already mentioned are not asked and not counted twice. Questions about noise, load, temperature or error codes need a running machine, so they are skipped when it does not start. An LLM can word the questions; it cannot tell how much a question is worth, so it does not choose them.

## Data

One stored case (Postgres, vectors next to it):

```json
{
  "case_id": "C-48211",
  "equipment_family": "Air Compressor CX",
  "equipment_type": "CX-450",
  "customer_description": "Unit won't start at all. No lights on the control panel.",
  "technician_notes": "No power to panel. Main contactor coil open. ...",
  "parts_replaced": ["CONTACTOR-M1"],
  "resolution_text": "Replaced main contactor.",
  "derived": {
    "outcome": "confirmed",
    "cause_id": "cx/electrical/main-contactor",
    "component": "main contactor", "failure_mode": "coil open",
    "label_source": "llm:haiku:2026-03-01", "label_evidence": "Main contactor coil open",
    "symptom_features": ["no_start", "panel_dark"],
    "embedding_model": "bge-m3", "embedding": "[1024 floats]"
  }
}
```

The cause catalog is a small table per family: cause_id, title, typical parts, example cases, reviewer, date.

To match a new case, the query service keeps a BM25 index and an HNSW vector index per family in memory. 100k x 1024 floats is about 410 MB. It takes the top 50 from each, fuses them, and runs the arithmetic above over at most 50 cases. On a laptop, with the sample and a local bge-m3, the whole fast path takes about 20 ms; in production the embedding call (100 to 300 ms) dominates.

## Processing

Initial 100k: export to S3, then two batch jobs, embeddings (minutes on one GPU, or a Bedrock embedding model) and LLM labelling with Bedrock batch inference (about 700 input and 60 output tokens per case, in the order of 100 USD at Haiku-class prices, to be checked). Then clustering per family and one expert review per large family.

About 500 a day: a "case closed" event goes to SQS, a Lambda labels, extracts and embeds it and writes it to Postgres. The query service loads the delta every 15 minutes and rebuilds fully at night. New-cause candidates are re-clustered weekly.

## Failure modes

| What breaks | How I would see it |
|---|---|
| LLM labels drift or are wrong | daily UNLABELLED share; 50 random labels reviewed weekly; labels that disagree with the parts used |
| Embedding model changed on one side | model name stored with every vector; the service refuses to start on a mismatch |
| Weak neighbours | top-1 cosine per query; share of queries with fewer than 2 effective neighbours |
| New type or family | no index for it: fall back to all families at lower weight, and alert |
| Over-confident probabilities | weekly check on newly closed cases: of causes shown at 60 to 70%, about that share must be right |
| Causes missing from the catalog | share of closed cases whose real cause was not on the list, per family |
| Slow answers | p95 of the fast path and of the embedding call |

## Stack, and where it hurts

- Query service: Python (FastAPI) on ECS Fargate, indexes in memory, two tasks behind a load balancer. Cheap and simple at 100k. At millions of cases, or many tenants with separate data, memory and rebuild time grow; the next step is OpenSearch (BM25 and vectors in one engine) at a higher fixed cost.
- Storage: Aurora PostgreSQL for cases, the catalog and an audit of every session; S3 for exports.
- Models: bge-m3 for embeddings, one version for query and corpus. On Bedrock, a Haiku-class model for labelling and a Sonnet-class model for the explanation. Data stays in the AWS region.
- Pipelines: SQS and Lambda daily, AWS Batch or Step Functions for backfills. Infrastructure in CDK.
- Frontend: a React panel inside the dispatcher's existing field-service screen, because dispatchers do not switch windows during a call.

## Costs of these choices

- The catalog depends on the LLM step and one expert review per family. Without the review, its quality is unknown.
- When learning symptoms per cause, "not mentioned" counts as "no". That biases the questions and is the first thing I would measure.
- A brand-new family has only the fallback.
- The in-memory design is the cheapest now and the first thing to replace at ten times the scale.
