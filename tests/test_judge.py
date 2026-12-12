from types import SimpleNamespace

from doclab import judge


class FakeClient:
    """Answers 'correct' when the graded answer contains model_dump, else 'incorrect'."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        graded = kwargs["messages"][-1]["content"].split("<answer>")[1]
        verdict = "correct" if "model_dump" in graded else "incorrect"
        text = f'{{"reason": "fake", "verdict": "{verdict}"}}'
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        )


def test_parse():
    assert judge.parse('{"reason": "ok", "verdict": "correct"}') == (True, "ok")
    assert judge.parse('noise {"verdict": "Incorrect", "reason": "x"} noise') == (False, "x")
    assert judge.parse("no json")[0] is None
    assert judge.parse('{"verdict": "maybe"}')[0] is None


def test_split_is_deterministic_and_by_question():
    assert judge.split_of("pyd-001") == judge.split_of("pyd-001")
    rows = judge.labelled("all")
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], set()).add(judge.split_of(r["id"]))
    assert all(len(s) == 1 for s in by_id.values())
    test_ids = {i for i, s in by_id.items() if s == {"test"}}
    assert 0.2 < len(test_ids) / len(by_id) < 0.45


def test_kappa():
    assert judge.kappa([(True, True), (False, False)]) == 1.0
    assert judge.kappa([(True, False), (False, True)]) < 0


def test_run_is_resumable(tmp_path):
    out = tmp_path / "runs.jsonl"
    fake = FakeClient()
    judge.run("fake-judge", "test", out, provider="ollama", client=fake)
    first = fake.calls
    assert first > 0 and len(judge.load_runs(out)) == first
    judge.run("fake-judge", "test", out, provider="ollama", client=fake)
    assert fake.calls == first  # nothing judged twice
    assert "fake-judge" in judge.report(out, "test")
