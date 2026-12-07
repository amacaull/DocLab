"""Ask one question to a model, without any retrieval.

Usage: uv run python -m doclab.ask --provider ollama --model qwen3.5:9b "question"
"""

import argparse

from doclab.llm import LLM, PROVIDERS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="ollama")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    c = LLM(args.provider, args.model).complete(args.question)
    print(c.text)
    print(
        f"\n[{c.provider}/{c.model}] {c.prompt_tokens} in + {c.completion_tokens} out tokens, "
        f"{c.latency_s:.2f}s"
    )


if __name__ == "__main__":
    main()
