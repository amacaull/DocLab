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

- `version_stated`: whether the question names the version (if not, the latest version is expected).
- `must_contain` / `must_not_contain`: regular expressions. An answer is correct if it matches all of
  the first and none of the second.
- `evidence`: the exact passage of `corpus/<source_file>` that answers the question
  (whitespace-insensitive). It is the oracle context, and later the retrieval target.
- `trap`: `renamed`, `removed`, `behavior` (same name, different behaviour) or `new` (only in the new version).

`uv run pytest` checks that every evidence is found in its source file.
