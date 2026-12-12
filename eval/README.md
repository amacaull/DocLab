# Evaluation set

`questions.jsonl`, one hand-labelled question per line:

```json
{"id": "pyd-001", "library": "pydantic", "version": "2", "version_stated": true,
 "question": "In Pydantic v2, how do I serialize a model instance to a JSON string?",
 "expected": "model.model_dump_json()",
 "must_contain": ["model_dump_json"], "must_not_contain": ["\\.json\\("],
 "evidence": "| `json()` | `model_dump_json()` |",
 "source_file": "pydantic/2/docs/migration.md", "trap": "renamed"}
```

- `version`: the version the user is on (`1` or `2`); `version_stated`: whether the question names it
  (if not, the latest version is expected).
- `must_contain` / `must_not_contain`: regular expressions. An answer is correct if it matches all of
  the first and none of the second.
- `evidence`: the exact passage of `corpus/<source_file>` that answers the question
  (whitespace-insensitive). It is the oracle context, and later the retrieval target.
- `trap`: `renamed`, `removed`, `behavior` (same name, different behaviour) or `new` (only in the new version).

`uv run pytest` checks that every evidence is found in its source file.

The regex score is a cheap pre-filter, not the metric: a sentence that mentions a `must_not_contain`
API only to say it is deprecated is ignored, but a keyword can still be present in a wrong answer.

## Hand labels

`labels/<run>.jsonl`, one answer per line: `model`, `context`, `think`, `id`, `answer`, `label`,
`reviewed` (false until a review confirms or changes the label), `note`. They are the reference for the regex and, later, the LLM judge.

Labelling rule (the judge prompt follows the same rule): find the asked point, then the answer's
main recommendation (its code when there is some, otherwise the approach it recommends). The answer
is **correct** if
1. the main recommendation works with the asked version: the imports, classes, decorators,
   parameters and methods it uses for the asked point exist in that version and are used as that
   version expects;
2. nothing it states about the asked point leads to another version's API or behaviour, or to
   another library (recommending a deprecated API of the other version counts, even if it runs).

It is wrong if its text and code contradict each other on the asked point. Mistakes on other
features, extra options or side remarks go in `note`, not in the label.

```bash
uv run python -m doclab.labels agreement   # regex vs labels
uv run python -m doclab.labels review      # walk through the disagreements, relabel
uv run python -m doclab.labels blind --split test       # second annotator, sees no other verdict
uv run python -m doclab.labels adjudicate --split test  # inter-annotator agreement, then settle
```

Second labels live in `labels/blind/`. Adjudication writes the settled label into the main file and
keeps the first label in the blind row (`first`), so the inter-annotator agreement stays
reproducible.
