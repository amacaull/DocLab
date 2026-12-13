"""Palier 3.4: answer with the k chunks found by the search, then compare with palier 1.

Same generator, system prompt and scoring as the palier 1 oracle condition; only the context
changes (k retrieved chunks instead of the labelled evidence). One trace per question is appended
to runs/palier3.jsonl (step "3.4"): retrieved chunks with scores, prompt, answer, tokens, latency.

Usage:
  uv run python -m doclab.rag run [--k 5] [--llm qwen3.5:9b]
  uv run python -m doclab.rag summary
"""

import argparse
import json
import math
import statistics
import time

from doclab import evalset
from doclab.chunk import Chunk
from doclab.embed import MODEL, search
from doclab.pilot import SYSTEM, wilson

RUNS = evalset.ROOT / "runs" / "palier3.jsonl"
PALIER1 = evalset.ROOT / "runs" / "palier1.jsonl"
LLM_MODEL = "qwen3.5:9b"


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """The palier 1 oracle prompt, with the retrieved chunks in place of the evidence."""
    excerpts = "\n\n---\n\n".join(c.text for c in chunks)
    return f"Documentation excerpts:\n{excerpts}\n\nQuestion: {question}"


def done_ids(path, k: int, llm: str, embed_model: str) -> set[str]:
    """Questions already answered with these settings (to resume an interrupted run)."""
    if not path.exists():
        return set()
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {
        r["id"]
        for r in rows
        if r.get("step") == "3.4" and (r["k"], r["llm"], r["embed_model"]) == (k, llm, embed_model)
    }


def run(k: int, llm_model: str, embed_model: str = MODEL) -> None:
    from sentence_transformers import SentenceTransformer

    from doclab.chunk import chunk_corpus
    from doclab.embed import embed_chunks
    from doclab.llm import LLM

    chunks = chunk_corpus()
    model = SentenceTransformer(embed_model)
    vectors = embed_chunks(chunks, model, embed_model)
    llm = LLM("ollama", llm_model)
    skip = done_ids(RUNS, k, llm_model, embed_model)
    RUNS.parent.mkdir(exist_ok=True)
    for q in evalset.load():
        if q.id in skip:
            continue
        start = time.perf_counter()
        hits = search(q.question, chunks, vectors, model, embed_model, k=k)
        retrieval_s = time.perf_counter() - start
        prompt = build_prompt(q.question, [c for _, c in hits])
        c = llm.complete(prompt, SYSTEM, think=False)
        s = evalset.score(q, c.text)
        target = evalset.normalize(q.evidence)
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "step": "3.4",
            "embed_model": embed_model,
            "k": k,
            "llm": llm_model,
            "id": q.id,
            "trap": q.trap,
            "version": q.version,
            "version_stated": q.version_stated,
            "retrieved": [
                {
                    "score": round(sc, 4),
                    "version": ch.version,
                    "file": ch.file,
                    "headings": ch.headings,
                }
                for sc, ch in hits
            ],
            "evidence_in_context": any(target in evalset.normalize(ch.text) for _, ch in hits),
            "correct": s.correct,
            "missing": s.missing,
            "forbidden": s.forbidden,
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.completion_tokens,
            "retrieval_s": round(retrieval_s, 3),
            "latency_s": round(c.latency_s, 3),
            "prompt": prompt,
            "answer": c.text,
        }
        with RUNS.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{q.id} {'ok' if s.correct else '--'}  {c.latency_s:.1f}s", flush=True)


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    """Exact paired test on the questions both runs answered.
    Returns (only a correct, only b correct, two-sided p-value)."""
    ids = a.keys() & b.keys()
    only_a = sum(a[i] and not b[i] for i in ids)
    only_b = sum(b[i] and not a[i] for i in ids)
    n = only_a + only_b
    if n == 0:
        return 0, 0, 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)


def latest(rows, key) -> dict:
    """Last row per key (a later run of the same question replaces an earlier one)."""
    out = {}
    for r in rows:
        out[key(r)] = r
    return out


def summary() -> str:
    questions = {q.id: q for q in evalset.load()}
    rows3 = [json.loads(line) for line in RUNS.read_text().splitlines()]
    rag = latest(
        (r for r in rows3 if r.get("step") == "3.4"),
        lambda r: (r["embed_model"], r["k"], r["llm"], r["id"]),
    )
    out = []
    for setting in sorted({key[:3] for key in rag}):
        rs = [r for key, r in rag.items() if key[:3] == setting]
        for r in rs:  # rescore with the current patterns, as in palier 1
            r["correct"] = evalset.score(questions[r["id"]], r["answer"]).correct
        out.append(f"\n{setting[2]} + {setting[0]}, k={setting[1]}")
        out.append(
            "| subset | n | correct | 95% CI | evidence in context | prompt tokens (mean) | latency p50 (s) |"
        )
        out.append("|---|---|---|---|---|---|---|")
        groups = {
            "all": rs,
            "v1": [r for r in rs if r["version"] == "1"],
            "v2": [r for r in rs if r["version"] == "2"],
        }
        for name, g in groups.items():
            n, ok = len(g), sum(r["correct"] for r in g)
            lo, hi = wilson(ok, n)
            ev = sum(r["evidence_in_context"] for r in g)
            out.append(
                f"| {name} | {n} | {ok}/{n} ({ok / n:.0%}) | [{lo:.2f};{hi:.2f}] | {ev}/{n} "
                f"| {statistics.mean(r['prompt_tokens'] for r in g):.0f} "
                f"| {statistics.median(r['latency_s'] for r in g):.1f} |"
            )
        out.append("\nevidence in context x correct:")
        for ev in (True, False):
            g = [r for r in rs if r["evidence_in_context"] == ev]
            out.append(
                f"  evidence {'found' if ev else 'missed'}: {sum(r['correct'] for r in g)}/{len(g)} correct"
            )

        mine = {r["id"]: r["correct"] for r in rs}
        p1 = [json.loads(line) for line in PALIER1.read_text().splitlines()]
        p1 = [
            r
            for r in p1
            if r.get("tag") == "1.3" and r["model"] == setting[2] and r["think"] == "off"
        ]
        out.append("\npaired test (McNemar, exact) against palier 1.3:")
        for context in ("none", "oracle"):
            other = latest((r for r in p1 if r["context"] == context), lambda r: r["id"])
            other = {i: evalset.score(questions[i], r["answer"]).correct for i, r in other.items()}
            a, b, p = mcnemar(mine, other)
            out.append(
                f"  rag {sum(mine.values())} vs {context} {sum(other[i] for i in mine if i in other)}: "
                f"only rag {a}, only {context} {b}, p = {p:.3f}"
            )

    recall = latest((r for r in rows3 if "rank" in r), lambda r: (r["model"], r["id"]))
    at5 = {}
    for (m, i), r in recall.items():
        at5.setdefault(m, {})[i] = r["rank"] is not None and r["rank"] <= 5
    models = sorted(at5)
    if len(models) > 1:
        out.append("\nrecall@5, paired test (McNemar, exact):")
        for x in range(len(models)):
            for y in range(x + 1, len(models)):
                a, b, p = mcnemar(at5[models[x]], at5[models[y]])
                out.append(
                    f"  {models[x]} vs {models[y]}: only first {a}, only second {b}, p = {p:.3f}"
                )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--llm", default=LLM_MODEL)
    sub.add_parser("summary")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.k, args.llm)
    print(summary())


if __name__ == "__main__":
    main()
