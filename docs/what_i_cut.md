# 5. What I cut, and why

- **The LLM labeller and the clustering.** Described in detail and stubbed (`causes.LlmCauseLabeler`). The 22 sample cases are labelled by a hand-written table instead. Building the real one needs real data and an expert to review it; three hours of prompt tuning on 22 cases would only produce something that looks finished.
- **The symptom feature extraction.** The feature list in `features.py` is hand-written for the sample. In production it comes out of the same LLM pass, per family, with reviewed question wording.
- **Urgency.** The README mentions it, and it matters for dispatch. It is a different question (safety, production down, contract SLA) with different inputs, and I would rather do the cause list properly than both badly.
- **The technician's view on site.** Same engine, different interaction: a checklist ordered by probability and by how quick each check is. Not built.
- **Calibration.** The probabilities come straight from the formula. A temperature fitted on held-out data is the next step; 22 cases are not enough to fit anything.
- **Learning from answers.** Answers given in live sessions should improve P(feature | cause) over time. Not built.
- **Cost of a check.** The next question is chosen only by information gain. A real version would also weigh how long the check takes ("battery voltage" is a 30-second check; "strip down the compressor head" is not).
- **Mixed-language cases and translation.** Left to the multilingual embedding model. No translation step, no per-language analysers.
- **Equipment type closeness.** All types in a family count the same when matching. A same-type bonus, or a family-to-family fallback for new types, is a later tuning step.
- **Frontend, auth, multi-tenancy, persistence of sessions, the deep-path explanation.** Not where the risk is.
- **A re-ranker.** Deliberately left out until it wins on our own test set (see the design note for why).

## What I would build next, in order

1. The LLM labeller on a few thousand real cases, and the 300-case expert review. This decides whether the approach works at all.
2. The time-split offline test from "How we know it works", with the per-type baseline.
3. Calibration on held-out data.
4. Then the query service on Fargate and the panel in the dispatcher UI, in shadow mode.
