# Palier 2 — Can an LLM judge replace the hand labels?

Goal: before measuring any RAG system, decide how answers are scored. Palier 1 showed that the
regex score drifts on hard questions (84% agreement with the labels), so an LLM judge was tested
against the hand labels before being trusted.

**Outcome: the judge was not retained.** It never reached the bar fixed beforehand, and the
regex ended up closer to the adjudicated labels than the judge. The regex is the correctness
metric from now on; the judge stays a diagnostic tool.

## Setup

- **Judge**: `openai/gpt-oss-120b` on Groq's free tier (200k tokens per rolling 24 h, about one
  pass over the dev split per day). A second candidate, `qwen/qwen3.8-27b`, was dropped: its free
  tier allows 1,000 output tokens per minute and a single verdict needs about 1,100.
- **Input**: the question, the user's version, the reference answer, the documentation excerpt
  and the answer to grade. The judge never sees the label. Output: `{"reason", "verdict"}`.
- **Split by question** (hash of the id, both contexts of a question on the same side): dev 192
  answers / 60 questions, test 124 answers / 38 questions. Some answers are identical across the
  pilot and full runs (temperature 0): judged once, counted twice.
- Every verdict is stored with the prompt version that produced it; runs resume after a quota
  stop.

### Rule fixed before measuring

1. The prompt is tuned on dev only, at most 3 versions; test is judged once, prompt frozen.
2. The judge is kept if, on test: agreement with the labels ≥ 90%, strictly better than the regex
   on the same answers, and ≤ 2% unreadable outputs.
3. If the judge and a label disagree and re-reading shows the label is wrong, the label is fixed
   and the fix is reported here.

## Tuning on dev

| Prompt | Agreement | Kappa | False + | False − | Regex, same answers |
|---|---|---|---|---|---|
| v1 | 175/192 (91%) | 0.82 | 4 | 13 | 86% |
| v2 | 176/187 (94%) | 0.88 | 1 | 10 | 86% |

Figures use the labels after 4 corrections found while reading disagreements (see below).

- **v1** was too strict on details outside the asked point (an invented helper method, a wrong
  description of a hook's arguments), wrong on some API facts (it rejected `@classmethod` under
  `@field_validator`, which is the documented usage, and `deprecated=True`, which is valid), and
  too lenient on v1 API in v2 answers (`class Config`, `.copy()`, `import ConfigDict` in v1 code).
- **v2** asks the judge to identify the asked point and the answer's main recommendation first,
  to check that every name used for the asked point exists in the user's version, to count a
  deprecated API of the other version and text/code contradictions as wrong, to ignore mistakes
  outside the asked point, and to only count API errors it is sure of. The prompt contains no
  fact specific to a question. The labelling rule (`eval/README.md`) was refined the same way.
- **Label fixes on dev** (4): two answers whose code does not do what the text claims, one whose
  text gives the arguments in the wrong order, one whose example misuses the function. All four
  were labelled correct and are wrong under the refined rule.
- v2 was frozen; no v3, to limit overfitting to dev.

## Test

| Reference labels | Judge | Regex |
|---|---|---|
| First-pass labels (pre-registered result) | 110/124 (89%), kappa 0.76 | 109/124 (88%) |
| Adjudicated labels | 106/124 (85%), kappa 0.68 — 2 false +, 16 false − | **117/124 (94%)** |

Reading the 14 test disagreements showed that most came from first-pass labels that had never
been re-read against the rule refined during tuning. Fixing only those labels would have moved
every correction toward the judge and inflated its score. Instead:

1. **A second annotator labelled all 124 test answers blind** (no first label, no regex, no
   judge verdict), with the written rule, the reference answer and the documentation excerpt.
2. **Inter-annotator agreement: 105/124 (85%), kappa 0.64.**
3. The 19 disagreements were adjudicated without the judge's verdicts: 9 settled for the first
   label, 10 for the second.
4. The judge's existing verdicts were scored against the adjudicated labels (no new calls).

Decision by the rule: **the judge is not retained**, against either reference.

## What we learned

- **The task has a real ambiguity floor.** Two annotators applying the same written rule agree
  on 85% of answers (kappa 0.64). The 90% bar was above that ceiling, measured afterwards; it is
  reported, not changed after the fact.
- **The judge reaches human-level agreement but leans strict**: 16 of its 18 errors on test are
  correct answers marked wrong, mostly over side details the rule says to ignore.
- **The regex is good enough for this trap.** Most traps are API names (renamed, removed, new),
  which patterns catch; with negation-aware scoring it matches the adjudicated test labels on 94%
  of answers, for free, deterministically, and it can run in CI.
- **Validating the judge was worth it.** Taken at face value (94% on dev), it would have been
  adopted; the held-out split and the second annotator showed it would have under-scored the RAG.

## Reproduce

```bash
uv run python -m doclab.judge run --model openai/gpt-oss-120b --split dev
uv run python -m doclab.judge run --model openai/gpt-oss-120b --split test
uv run python -m doclab.judge report
uv run python -m doclab.labels blind --split test        # second annotation
uv run python -m doclab.labels adjudicate --split test   # agreement, then settle
```

## Next

Palier 3: the RAG itself (chunking that keeps code examples with their text, local embeddings,
retrieval), scored with the regex for correctness and the labelled evidence for retrieval
recall.
