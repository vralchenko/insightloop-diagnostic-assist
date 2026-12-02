# 4. How I would know it works

## What to measure against

There are no labels, so the first step is to make a reference set:

1. Run the cause labeller on all closed cases.
2. A service expert checks 300 labels, stratified by family and including the small types. This tells us how often the labeller is right. Target: at least 85% agreement. Below that, nothing downstream can be trusted, and the labeller is the thing to fix.
3. For the outcome that matters to the business, there is a reference that needs no labelling at all: `parts_replaced`. "Was the part that was finally used among the parts we suggested?" is the cleanest measure of "right parts on the van".

## Offline test

Time split, never random: build the engine on cases before a date, test on the month after. Random splits leak (the same machine, the same week, the same technician's wording).

For each test case, give the engine only what a dispatcher has (description, type, family). Answer its questions from the case's own notes. Measure:

- top-1 and top-3 cause accuracy, before and after questions;
- parts recall: share of cases where the parts finally used were in the suggested list;
- calibration: reliability per probability band (of causes shown at 60 to 70%, how many were right) and Brier score;
- share of "low confidence" answers, and how often "other" was the truth;
- questions asked per case;
- fast-path latency p95.

Baseline: the most frequent causes for the equipment type. The engine has to beat that clearly, otherwise a static "top causes per type" list is the better product.

## What the sample says (smoke test only)

`eval/leave_one_out.py --dense` on the 22 sample cases: 18 have a confirmed cause, and only 9 of those have a cause that appears in another sample case at all.

| On those 9 cases | Engine | After questions | Baseline (most frequent in family) |
|---|---|---|---|
| true cause ranked first | 5 / 9 | 8 / 9 | 0 / 9 |
| true cause in top 3 | 9 / 9 | 9 / 9 | 6 / 9 |
| Brier score (lower is better) | 0.66 | 0.51 | 0.86 |

With keyword search only, the engine ranks the true cause first in 3 of 9 and in the top 3 in 5 of 9. For the other 9 cases the true cause exists nowhere else in the sample, so only "other" could be right; the engine gives "other" 29% on average there, against 24% on the cases it can know. That gap should be much larger, and with 21 cases of history it cannot be.

An earlier version scored 9 / 9 after questions. One of the questions that "helped" asked a machine that does not start whether it gets worse under load. After making such questions impossible, it is 8 / 9. A lucky question that makes no sense is not a result, which is also why every question needs a human look before it goes live.

These numbers prove only that the parts work together. The hand-written labels, the feature list and the cosine floor were all made by looking at these same 22 cases, and the simulated answers come from the technician's own notes, so the "after questions" column is optimistic.

## Online

Shadow mode first: the engine runs on live cases, dispatchers do not see it, and we compare its suggestions with what the technician found. Then an A/B test by dispatcher group or region, measuring:

- first-time fix rate (the business goal);
- parts returned unused, and second visits caused by a missing part;
- how often dispatchers ask the suggested question, and how often they override the top cause.

## What would make me stop and rethink

- Expert agreement with the cause labels below 80%: the catalog is wrong and everything built on it is wrong.
- After questions, top-3 accuracy not at least 15 points above the per-type baseline.
- Calibration off by more than 10 points in the bands that drive decisions (50 to 80%).
- Dispatchers skipping the questions in more than half of the calls: the interaction is wrong, not the maths.
- "Other" being the truth in more than 25% of cases in a big family: the catalog is missing causes, or similar-case search does not work for that family.
