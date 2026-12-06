# 4. How I would know it works

## A reference to measure against

1. Run the LLM labeller on all closed cases.
2. A service expert checks 300 labels, spread over families and including small types. Target: at least 85% agreement. If it is lower, fix the labeller first; nothing downstream can be trusted.
3. For the business question, "were the right parts on the van?", `parts_replaced` is a reference that needs no labelling.

## Offline test

Split by time: build on cases before a date, test on the month after. A random split leaks the same machine, week and technician into both sides.

Each test case gets only what a dispatcher has: description, type and family. The questions are answered from the case's own notes. I would measure top-1 and top-3 cause accuracy before and after questions, how often the parts finally used were in the suggested list, calibration per probability band, the Brier score, how often "other" was the truth, questions per case, and p95 latency.

The baseline is the most frequent causes for the equipment type. If the engine does not beat it clearly, a static "top causes per type" list is the better product.

## What the sample shows

`eval/leave_one_out.py --dense` on the 22 cases. 18 have a confirmed cause; for 9 of them the same cause also appears in another sample case.

| On those 9 cases | Engine | After questions | Baseline |
|---|---|---|---|
| true cause first | 5 / 9 | 8 / 9 | 0 / 9 |
| true cause in top 3 | 9 / 9 | 9 / 9 | 6 / 9 |
| Brier score (lower is better) | 0.66 | 0.51 | 0.86 |

With keyword search only: first in 3 of 9, top 3 in 5 of 9. For the other 9 cases only "other" can be right; the engine gives "other" 29% there and 24% on the cases it can know. With 21 cases of history that gap cannot be large.

This only shows that the parts work together. The rules, the feature list and the cosine floor were made by looking at these 22 cases, and the answers come from the technician's notes, so the "after questions" column is optimistic. An earlier version had 9 of 9 there, helped by a question that asked a dead machine about load.

## Online

First shadow mode: the engine runs on live cases, dispatchers do not see it, and its answers are compared with what technicians found. Then an A/B test by dispatcher group, measuring first-time fix rate, parts returned unused, second visits caused by a missing part, and how often dispatchers use the questions or override the top cause.

## When I would stop and rethink

- Expert agreement with the labels below 80%: the catalog is wrong, and so is everything built on it.
- After questions, top-3 accuracy less than 15 points above the per-type baseline.
- Calibration off by more than 10 points in the 50 to 80% bands, where decisions are made.
- Dispatchers skip the questions in more than half of the calls: then the interaction is the problem.
- "Other" is the truth in more than 25% of cases in a large family: causes are missing from the catalog, or search does not work for that family.
