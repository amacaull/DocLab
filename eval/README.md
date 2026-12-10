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

Labelling rule: an answer is **correct** if its main recommendation (the code, when there is some)
works with the asked version and nothing it states about the asked point would lead the user to the
other version's API or behaviour. Errors outside the asked point go in `note`, not in the label.

```bash
uv run python -m doclab.labels agreement   # regex vs labels
uv run python -m doclab.labels review      # walk through the disagreements, relabel
```
