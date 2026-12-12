"""One client for every LLM provider: local Ollama or a hosted OpenAI-compatible API.

Every call returns the text plus what the harness measures: tokens and latency.
"""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

PROVIDERS = {
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
    },
}


@dataclass(frozen=True)
class Completion:
    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class LLM:
    def __init__(self, provider: str, model: str, temperature: float = 0.0, client=None):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}, expected one of {list(PROVIDERS)}")
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.client = client or self._make_client(provider)

    @staticmethod
    def _make_client(provider: str) -> OpenAI:
        load_dotenv()
        conf = PROVIDERS[provider]
        key = os.environ.get(conf["key_env"]) if conf["key_env"] else "ollama"
        if not key:
            raise RuntimeError(f"{conf['key_env']} is not set (put it in .env)")
        # hosted free tiers rate-limit: let the client back off and retry on 429
        return OpenAI(base_url=conf["base_url"], api_key=key, max_retries=8)

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        think: bool | None = None,
        json_output: bool = False,
    ) -> Completion:
        """think: None = model default, False = no reasoning, True = reasoning on.
        json_output: ask the provider for a JSON object."""
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        extra = {}
        if think is not None:
            extra["reasoning_effort"] = "medium" if think else "none"
        if json_output:
            extra["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, **extra
        )
        latency = time.perf_counter() - start
        usage = resp.usage
        return Completion(
            text=resp.choices[0].message.content or "",
            provider=self.provider,
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
        )
