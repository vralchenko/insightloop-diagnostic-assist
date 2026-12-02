# 5. What I cut

- The LLM labeller and the clustering. Described and stubbed in `causes.LlmCauseLabeler`; the 22 cases use a hand-written table. A real one needs real data and an expert to review it, and prompt tuning on 22 cases would only look finished.
- Symptom extraction. The feature list in `features.py` is hand-written for the sample; in production the same LLM pass extracts features per family.
- Urgency. It matters for dispatch, but it depends on other inputs (safety, production stopped, contract SLA). I chose to do the cause list properly.
- The technician's view on site: the same engine with a checklist ordered by probability and by how quick each check is.
- Calibration. 22 cases are too few to fit anything; a temperature on held-out data is the next step.
- Learning from answers given in live sessions.
- The cost of a check. Questions are chosen by information gain only; a real version would prefer a 30-second battery check over a strip-down.
- Translation and per-language analysers. The multilingual embeddings handle languages.
- Type closeness. All types in a family count the same; a same-type bonus is later tuning.
- Frontend, auth, multi-tenancy, session storage and the LLM explanation.
- A re-ranker, until it wins on our own test set.

## Next, in this order

1. The LLM labeller on a few thousand real cases, and the 300-label expert review. This decides whether the approach works.
2. The time-split offline test against the per-type baseline.
3. Calibration on held-out data.
4. The query service on Fargate and the panel in the dispatcher UI, in shadow mode.

## Improvements I would make after that

- Labels from the technician. When closing a case, the technician confirms the cause with one tap from the list the dispatcher saw, or types "other". Real labels then grow from the first day, and the LLM labeller only has to cover the old cases.
- Decide on parts, not only causes. P(part needed) is the sum over causes of P(cause) x P(part | cause). Load a part when that probability times the cost of a second visit is higher than the cost of carrying it, within the van's space. This targets first-time fix directly.
- Use the machine's own history. Past cases with the same serial number are the strongest evidence there is: in the sample, "battery dead again, third time this month" turned out to be the alternator. They would be a second neighbour source with their own weight.
- Add manuals and service bulletins as evidence. They help most where case history is thin: rare types and new models.

