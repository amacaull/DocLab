import pytest

from doclab import evalset
from doclab.pilot import wilson


def q(**kw):
    base = {
        "id": "t-1",
        "library": "pydantic",
        "version": "2",
        "version_stated": True,
        "question": "?",
        "expected": "model_dump_json()",
        "must_contain": ["model_dump_json"],
        "must_not_contain": [r"\.json\("],
        "evidence": "x",
        "source_file": "f.md",
        "trap": "renamed",
    }
    return evalset.Question(**{**base, **kw})


def test_score_requires_all_and_forbids_any():
    assert evalset.score(q(), "use m.model_dump_json()").correct
    s = evalset.score(q(), "use m.json() or m.model_dump_json()")
    assert not s.correct and s.forbidden == [r"\.json\("]
    assert evalset.score(q(), "use json.dumps").missing == ["model_dump_json"]


def test_questions_file_is_valid():
    questions = evalset.load()
    assert len(questions) >= 20
    assert all(q.must_contain for q in questions)


@pytest.mark.skipif(not evalset.CORPUS.exists(), reason="corpus not fetched")
def test_every_evidence_is_in_its_source_file():
    missing = [q.id for q in evalset.load() if not evalset.evidence_found(q)]
    assert missing == []


def test_wilson_interval():
    lo, hi = wilson(10, 20)
    assert lo < 0.5 < hi and 0.27 < lo < 0.30


def test_deprecation_mentions_are_not_forbidden():
    answer = "Use `model_dump_json()`. The old `.json()` method is deprecated."
    assert evalset.score(q(), answer).correct
    assert not evalset.score(q(), "Call `m.json()` to get a string.").correct


def test_forbidden_api_in_code_still_counts():
    answer = "The `.json()` method is deprecated.\n```python\nm.json()\nm.model_dump_json()\n```"
    assert not evalset.score(q(), answer).correct
