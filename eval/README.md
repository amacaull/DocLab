# Evaluation set

`questions.jsonl`, one hand-labelled question per line:

```json
{"id": "pyd-001", "library": "pydantic", "version": "2", "version_stated": true,
 "question": "In Pydantic v2, how do I convert a model to a dict?",
 "expected": "model.model_dump()", "must_contain": ["model_dump"], "must_not_contain": [".dict("],
 "source": "https://docs.pydantic.dev/2.14/concepts/serialization/", "trap": "renamed"}
```

- `version_stated`: whether the question names the version (if not, the latest version is expected).
- `trap`: `renamed`, `removed`, `behavior` (same name, different behaviour) or `new` (only in the new version).
