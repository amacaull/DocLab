from types import SimpleNamespace

import pytest

from doclab.llm import LLM


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.last = None

    def create(self, **kwargs):
        self.last = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="model_dump()"))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
        )


def test_complete_returns_text_tokens_and_latency():
    fake = FakeClient()
    c = LLM("ollama", "m", client=fake).complete("q", system="s")
    assert c.text == "model_dump()"
    assert (c.prompt_tokens, c.completion_tokens) == (12, 3)
    assert c.latency_s >= 0
    assert fake.last["messages"][0] == {"role": "system", "content": "s"}
    assert fake.last["temperature"] == 0.0


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        LLM("nope", "m", client=FakeClient())
