"""Palier 1 pilot: does the trap work, and which local model generates best?

Each model answers every question in each condition:
  context = none (closed book) or oracle (the labelled evidence is given)
  think   = off or on (reasoning)
Every answer is appended to runs/palier1.jsonl; `summary` rebuilds the table from that file.

Usage:
  uv run python -m doclab.pilot run --models qwen3.5:9b llama3.1:8b --tag 1.1
  uv run python -m doclab.pilot summary [--by trap|version|version_stated]
"""

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from openai import APIError

from doclab import evalset
from doclab.llm import LLM

RUNS = evalset.ROOT / "runs" / "palier1.jsonl"

SYSTEM = (
    "You are a Python documentation assistant. Answer concisely: at most five sentences and "
    "one short code block. Describe only the API of the version you answer for; do not "
    "compare with other versions."
)


def prompt(q: evalset.Question, context: str) -> str:
    if context == "oracle":
        return f"Documentation excerpt:\n{q.evidence}\n\nQuestion: {q.question}"
    return q.question


def run(models: list[str], contexts: list[str], thinks: list[str], out: Path, tag: str) -> None:
    questions = evalset.load()
    out.parent.mkdir(exist_ok=True)
    for model in models:
        llm = LLM("ollama", model)
        for think in thinks:
            for context in contexts:
                label = f"{model} context={context} think={think}"
                ok = 0
                for q in questions:
                    try:
                        c = llm.complete(prompt(q, context), SYSTEM, think=think == "on")
                    except APIError as e:  # e.g. model without reasoning support
                        print(f"{label}: skipped ({e})")
                        break
                    s = evalset.score(q, c.text)
                    ok += s.correct
                    record = {
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "tag": tag,
                        "model": model,
                        "context": context,
                        "think": think,
                        "id": q.id,
                        "trap": q.trap,
                        "version": q.version,
                        "version_stated": q.version_stated,
                        "correct": s.correct,
                        "missing": s.missing,
                        "forbidden": s.forbidden,
                        "prompt_tokens": c.prompt_tokens,
                        "completion_tokens": c.completion_tokens,
                        "latency_s": round(c.latency_s, 3),
                        "answer": c.text,
                    }
                    with out.open("a") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                else:
                    print(f"{label}: {ok}/{len(questions)}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summary(path: Path, by: str | None = None) -> str:
    """Regex score (rescored with the current patterns) per run tag, model, context and think."""
    questions = {q.id: q for q in evalset.load()}
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        r["correct"] = evalset.score(questions[r["id"]], r["answer"]).correct  # current scoring
        split = str(r.get(by, "?")) if by else ""
        groups[(r.get("tag", "1.1"), r["model"], r["context"], r["think"], split)].append(r)
    rows = [
        (
            f"| tag | model | context | think | {by or ''} | correct | 95% CI | out tokens (mean) "
            "| latency p50 (s) |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (tag, model, context, think, split), rs in sorted(groups.items()):
        k, n = sum(r["correct"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        tokens = statistics.mean(r["completion_tokens"] for r in rs)
        p50 = statistics.median(r["latency_s"] for r in rs)
        rows.append(
            f"| {tag} | {model} | {context} | {think} | {split} | {k}/{n} | [{lo:.2f} ; {hi:.2f}] "
            f"| {tokens:.0f} | {p50:.1f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--contexts", nargs="+", default=["none", "oracle"])
    r.add_argument("--think", nargs="+", default=["off", "on"])
    r.add_argument("--out", type=Path, default=RUNS)
    r.add_argument("--tag", required=True, help="run label, e.g. 1.3")
    s = sub.add_parser("summary")
    s.add_argument("--file", type=Path, default=RUNS)
    s.add_argument("--by", choices=["trap", "version", "version_stated"])
    args = parser.parse_args()

    if args.cmd == "run":
        run(args.models, args.contexts, args.think, args.out, args.tag)
        print(summary(args.out))
    else:
        print(summary(args.file, args.by))


if __name__ == "__main__":
    main()
