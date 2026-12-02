# Diagnostic Assist (InsightLoop take-home)

Viktor Ralchenko, for the Software Engineer (Pirate & Architect) role. Assignment: [insight-loop/swe-take-home](https://github.com/insight-loop/swe-take-home).

Read in this order:

1. [The product](docs/product.md), with a walk-through of sample case C-48377
2. [Design note](docs/design_note.md)
3. The code in `src/diagnostic_assist/`
4. [How I would know it works](docs/how_we_know.md)
5. [What I cut](docs/what_i_cut.md)

## Which component, and why

I built the step from similar old cases to cause probabilities and the next question.

Finding similar cases worries me less. Hybrid search is well understood, and I have measured it on real multilingual data before. The step after it can be wrong without anyone noticing. Old cases have no cause labels. Their outcomes are messy: unit swaps, "no fault found", repairs without parts, one failure under two part codes. Many equipment types have only a few dozen cases, and the same symptom often has different causes. If this step turns thin evidence into confident numbers, the van leaves with the wrong parts.

## What is built and what is stubbed

| Step | File | State |
|---|---|---|
| Text normalisation, one token per error code (E-207 = E207 = err 207) | `text.py` | built |
| Similar cases: BM25 + bge-m3, rank fusion, relevance floor | `retrieval.py` | built, brute-force vectors instead of HNSW |
| Cause labels for old cases | `causes.py` | hand-written rules for the 22 cases; the LLM labeller is a documented stub |
| Cause probabilities with a prior and an "other" bucket | `estimator.py` | built |
| Next question and answer update | `questions.py` | built |
| Symptom features | `features.py` | hand-written for the sample; the LLM labeller would extract them |
| Session and stop rules | `service.py` | built; the LLM explanation is a documented stub |

## Run it

Python 3.11+. The core has no dependencies. Tests need pytest. The multilingual search needs `sentence-transformers`, which downloads BAAI/bge-m3 (about 2.3 GB) on first use.

```bash
pip install -e ".[dev,dense]"

python -m pytest -q                                        # 33 tests, offline
PYTHONPATH=src python -m diagnostic_assist demo --dense    # the walk-through
PYTHONPATH=src python -m diagnostic_assist demo            # same call, keyword search only
PYTHONPATH=src python eval/leave_one_out.py --dense        # smoke test on the 22 cases
PYTHONPATH=src python -m diagnostic_assist diagnose "Water leaking from the machine" --type CH-200 --dense
```

`data/sample_cases.json` is copied unchanged from the assignment.

## How I used AI

Claude Code (Claude Opus) worked with me as a pair. It wrote most of the code, the tests and the first drafts of the docs. I decided which component to build (from the options we discussed), picked the walk-through case, chose bge-m3 so the numbers compare with my earlier evaluation, and kept the LLM steps as documented stubs, because faking them on 22 cases would prove nothing. I checked every number in the docs against the code output.

Things the first version got wrong, found by running it on the sample or in my review:

- The cosine floor was 0.5, taken from my retail evaluation. bge-m3 gives short unrelated texts 0.38 to 0.55, so unrelated cases voted. Now 0.6.
- One shared word was enough to vote. "Display" put two compressor-valve cases on top of a German "dead machine" call. Now a case needs the cosine floor or a shared error code.
- Question likelihoods were smoothed towards 0.5, so all questions scored about the same. Now they are smoothed towards the feature's base rate.
- A case with no similar cases got 100% "other" and ignored the family history. The prior now counts as evidence.
- A machine that does not start was asked whether it gets worse under load. Questions about noise, load, temperature and error codes now need a running machine. This cost one case in the smoke test (9 of 9 became 8 of 9).
- Model names such as CX-450 matched the error-code pattern, so a shared model name let a case vote. Fixed, with a test.

## Time

The first version took about one hour with Claude Code. Review and the fixes above came after that, inside the three hours. With AI the typing is fast, so there is more code here than three hours of typing would give. I have checked all of it and can explain every decision and number.
