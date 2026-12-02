# Diagnostic Assist: InsightLoop take-home

Viktor Ralchenko, submission for the Software Engineer (Pirate & Architect) role. Assignment: [insight-loop/swe-take-home](https://github.com/insight-loop/swe-take-home).

## Read in this order

1. [What the product is](docs/product.md), with the walk-through of sample case C-48377 ("Maschine startet nicht, keine Anzeige am Display").
2. [Design note](docs/design_note.md)
3. The implemented component (this repo, `src/diagnostic_assist/`), see below.
4. [How I would know it works](docs/how_we_know.md)
5. [What I cut](docs/what_i_cut.md)

## The component I built, and why this one

The cause probability engine: from similar old cases to a list of causes with probabilities, and the next question to ask. Finding similar cases is the part I am least worried about: hybrid keyword and embedding search is well understood, and I have measured it before on real multilingual data. The risky part is what comes after. The neighbours have no cause labels, their outcomes are inconsistent (unit swaps, no fault found, part-less repairs, one failure under two part codes), many equipment types have only a few dozen cases, and look-alike symptoms have different causes. If this step turns thin evidence into confident numbers, the dispatcher loads the wrong parts with confidence, and the whole product fails at the one thing it is for. So this is the step I wanted to see working on real sample data.

## What is implemented and what is stubbed

| Step | File | State |
|---|---|---|
| Normalise text, canonical error codes (E-207 = E207 = err 207) | `text.py` | implemented |
| Hybrid retrieval: BM25 + bge-m3, RRF, relevance floor, rank weights | `retrieval.py` | implemented (brute-force vectors instead of HNSW) |
| Cause labels for old cases | `causes.py` | hand-written rules for the 22 cases; the LLM labeller is a documented stub |
| Cause probabilities with hierarchical prior and "other" bucket | `estimator.py` | implemented |
| Next question by expected information gain, Bayes update | `questions.py` | implemented |
| Symptom features | `features.py` | hand-written list for the sample; production extracts them with the LLM labeller |
| Session: start, answer, stop rules | `service.py` | implemented; the deep-path LLM explanation is a documented stub |

## Run it

Python 3.11+. The core has no dependencies; tests need pytest; the multilingual channel needs `sentence-transformers` (downloads BAAI/bge-m3, about 2.3 GB, on first use).

```bash
pip install -e ".[dev,dense]"            # or just: pip install pytest sentence-transformers

python -m pytest -q                       # 33 tests, offline, about 1 s
PYTHONPATH=src python -m diagnostic_assist demo --dense    # the walk-through from docs/product.md
PYTHONPATH=src python -m diagnostic_assist demo            # same call, keyword search only
PYTHONPATH=src python eval/leave_one_out.py --dense        # smoke test on the 22 cases
PYTHONPATH=src python -m diagnostic_assist diagnose "Water leaking from the machine" --type CH-200 --dense
```

`data/sample_cases.json` is copied unchanged from the assignment repository.

## Where I used AI, and where it was wrong

I worked with Claude Code (Claude Opus) as a pair: it drafted most of the code, tests and the first versions of the documents; the product definition, the choice of component and the design decisions were discussed and decided by me, and I checked every number against the code output.

Places where the first draft was wrong and was changed after running it on the sample:

- **Cosine floor.** The draft used 0.5, the value from my earlier retail evaluation. On these short symptom texts bge-m3 gives 0.38 to 0.55 even for unrelated pairs, so 0.5 let unrelated cases vote. Changed to 0.6, which sits in the gap on this sample.
- **A shared word was enough to vote.** With keyword matching allowed on its own, "display" put two compressor-valve cases on top of a German "dead machine" call. Now only the cosine floor or a shared error code lets a case vote.
- **Question smoothing.** The draft smoothed P(feature | cause) towards 0.5. That made "other" look different from every cause for every feature, and all questions scored the same. Now it smooths towards the feature's base rate.
- **No neighbours meant 100% "other".** A CX-300 case (the only one of its type) got no similar cases and the draft put everything into "other", ignoring the family history. The prior now counts as evidence in P(other).

Found in my review after the first version:

- **A dead machine was asked about load.** Information gain picked "Does it get worse under load?" for a machine that does not start. Questions about noise, load, temperature and error codes now need a running machine. This cost one case in the smoke test (9 / 9 became 8 / 9 after questions), which I prefer to a lucky nonsense question.
- **Model names counted as error codes.** "CX-450" matches the error-code pattern, so any old case mentioning the same model could vote. Model names are now excluded; a test covers it.

My own calls: which component to build, the "dead machine" walk-through (the sample's clearest case of look-alike symptoms with different causes), bge-m3 as the embedding model so the numbers are comparable with my earlier evaluation, and keeping the LLM steps as documented stubs instead of faking them on 22 cases.

## Time

About one hour of wall-clock time for the first version with Claude Code as a pair, then my review and the fixes above, well inside the three hours. The AI made the typing fast, so there is more code here than three hours of typing would give; the decisions and the numbers are the part I am ready to defend.
