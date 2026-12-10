# Palier 1 — Evaluation set and pilot

Goal: build a hand-labelled evaluation set on which a local model actually falls into the
"right answer, wrong version" trap, pick the default generator, and check how far an automatic
score can be trusted.

## Setup

- **Questions** (`eval/questions.jsonl`): 98 Pydantic questions, each with the expected answer,
  `must_contain` / `must_not_contain` regexes, and an `evidence` passage copied from the corpus
  (checked by the tests).
  - 69 for a v2 user (the latest version is expected when the question names none), 29 for a
    v1 user (version always stated).
  - Traps: `renamed` 39, `new` 21 (incl. minor-version features: `OnErrorOmit` 2.6, `FailFast`
    2.8, `default_factory` with data 2.10, `validate_by_name` 2.11, `exclude_if` 2.12,
    `polymorphic_serialization` 2.13, `__namespace__` 2.14), `behavior` 20, `removed` 18.
  - 56 questions do not name the version.
- **Conditions**: closed book (`none`) or with the labelled evidence as context (`oracle`);
  reasoning off or on.
- **Prompt**: answer in at most five sentences and one code block, describe only the asked
  version.
- **Hand labels** (`eval/labels/`): an answer is correct if its main recommendation (the code,
  when there is some) works with the asked version and nothing it states about the asked point
  would lead to the other version's API or behaviour.

### Rule fixed before measuring (pilot)

1. Keep the model and reasoning setting with the best oracle accuracy.
2. The trap works if closed-book accuracy is clearly below oracle accuracy.
3. A gap of less than 2 questions out of 20 is a tie: fewer output tokens, then lower p50
   latency, decide.
4. With n = 20 the 95% interval is about ±20 points: the pilot validates the setup and picks a
   default, it does not support a statistical conclusion.

## 1.1 — Pilot (20 questions, 2 models)

| Model | Context | Reasoning | Correct (labels) | Output tokens | Latency p50 |
|---|---|---|---|---|---|
| qwen3.5:9b | none | off | 15/20 | 125 | 4.9 s |
| qwen3.5:9b | none | on | 17/20 | 2,144 | 64.7 s |
| qwen3.5:9b | oracle | off | 19/20 | 121 | 5.1 s |
| qwen3.5:9b | oracle | on | 20/20 | 1,623 | 58.5 s |
| llama3.1:8b | none | off | 2/20 | 98 | 6.1 s |
| llama3.1:8b | oracle | off | 8/20 | 91 | 6.0 s |

- **Decision**: oracle 19 vs 20 is a tie, so the cheaper setting wins: **qwen3.5:9b, reasoning
  off**. Reasoning buys 2 closed-book answers for ~17× the tokens and ~12× the latency.
- **The trap** worked on llama (2 → 8) but barely on qwen (15 → 19): the pilot questions were
  well-known renames. qwen's real errors were on details (`min_items` vs `min_length`, `AnyUrl`
  trailing slash, `json_schema_extra`, `Generic` without `BaseModel`).

## 1.2 — How far can the regex be trusted?

| Scoring | Agreement with labels (pilot, 120 answers) | False + | False − |
|---|---|---|---|
| First version | 95/120 (79%) | 7 | 18 |
| Negation-aware, fixed patterns | 112/120 (93%) | 8 | 0 |

- False negatives came from answers citing the old API to say it is deprecated (frequent with
  oracle context, since migration-guide evidence contains both names) and from three pattern
  bugs. Sentences that mention an API only to call it deprecated, removed or replaced are now
  ignored by `must_not_contain`; code blocks are always checked.
- The remaining false positives are wrong answers that contain the right keyword. A regex cannot
  catch them.

## 1.3 — Full set (98 questions, qwen3.5:9b, reasoning off)

| Subset | Closed book | Oracle |
|---|---|---|
| **All (98)** | **43 (44%)** | **69 (70%)** |
| v1 user (29) | 14 | 19 |
| v2 user (69) | 29 | 50 |
| New questions only (78) | 28 | 50 |
| `behavior` (20) | 9 | 16 |
| `new` (21) | 8 | 11 |
| `removed` (18) | 9 | 13 |
| `renamed` (39) | 17 | 29 |

Mean output: 155 tokens closed book, 129 with oracle; latency p50 6.0 s.

- **The trap now works on a recent model**: 44% closed book. For v1 users, qwen answers with the
  v2 API (`model_construct`, `model_rebuild`, `BaseModel + Generic`) or claims a v1 feature does
  not exist (`each_item`, `skip_on_failure`, `__post_init_post_parse__`). For recent v2 features,
  it says the feature does not exist. When the question does not name Pydantic, it sometimes
  answers for another library (Django, Apache NiFi, standard dataclasses).
- **A one-sentence oracle is not enough (70%)**: the model finds the right name but misuses it
  (`Field(on_error=OnErrorOmit())`, `items: list[int] = FailFast()`, `exclude_if` passed to
  `model_dump`), or imports `ConfigDict` in v1 code. Retrieval should return chunks that include
  the code examples, not isolated sentences.
- **The regex degrades on hard questions**: 165/196 (84%) agreement with the labels, 26 false
  positives, 5 false negatives. A judge aligned on the labels is needed before measuring the RAG.
- Three disputed behaviours were checked by running Pydantic 2.14.4: `m.model_fields` on an
  instance works with a deprecation warning (no `AttributeError`); `polymorphic_serialization`
  must be a boolean; a `dict` field rejects a list of pairs with a `ValidationError`.

## Reproduce

```bash
uv run python -m doclab.pilot run --models qwen3.5:9b llama3.1:8b --tag 1.1
uv run python -m doclab.pilot run --models qwen3.5:9b --think off --tag 1.3
uv run python -m doclab.pilot summary --by version
uv run python -m doclab.labels agreement --file eval/labels/palier1.jsonl
uv run python -m doclab.labels agreement --file eval/labels/palier1.3.jsonl --by version
```

## Next

Palier 2: an LLM judge on a free hosted model, aligned on the 316 labelled answers before it is
trusted, with part of the labels held out to check that the judge prompt was not tuned to them.
