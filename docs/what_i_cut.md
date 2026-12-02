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
