"""Retrieval quality: does the search find the chunk that holds each question's evidence?

Usage: uv run python -m doclab.recall [--model NAME] [--check]
Per-question results are appended to runs/palier3.jsonl.
--check compares recall@k with eval/recall_baseline.json and exits 1 below it (used by the CI).
"""

import argparse
import json
import sys
import time

import numpy as np

from doclab import evalset
from doclab.chunk import Chunk, chunk_corpus
from doclab.embed import MODEL, PREFIXES, embed_chunks
from doclab.pilot import wilson

RUNS = evalset.ROOT / "runs" / "palier3.jsonl"
BASELINE = evalset.ROOT / "eval" / "recall_baseline.json"
KS = (1, 5, 10)


def evidence_rows(chunks: list[Chunk], evidence: str) -> set[int]:
    """Positions of the chunks that contain the whole evidence passage."""
    target = evalset.normalize(evidence)
    return {i for i, c in enumerate(chunks) if target in evalset.normalize(c.text)}


def rank_of(scores: np.ndarray, relevant: set[int]) -> int | None:
    """1-based rank of the best-placed relevant chunk; None if there is none."""
    if not relevant:
        return None
    order = np.argsort(-scores, kind="stable")
    for rank, i in enumerate(order, 1):
        if i in relevant:
            return rank
    return None


def evaluate(questions, chunks: list[Chunk], vectors, model, model_name: str, k: int = 5):
    """One row per question: rank of its evidence, and the versions of the top-k chunks."""
    prefix = PREFIXES[model_name]["query"]
    queries = model.encode(
        [prefix + q.question for q in questions], normalize_embeddings=True, convert_to_numpy=True
    )
    scores = vectors.astype(np.float32) @ queries.astype(np.float32).T  # (chunks, questions)
    rows = []
    for j, q in enumerate(questions):
        top = np.argsort(-scores[:, j], kind="stable")[:k]
        rows.append(
            {
                "id": q.id,
                "version": q.version,
                "version_stated": q.version_stated,
                "rank": rank_of(scores[:, j], evidence_rows(chunks, q.evidence)),
                "top_versions": [chunks[i].version for i in top],
            }
        )
    return rows


def report(rows: list[dict], label: str) -> str:
    """recall@k (with 95% interval) and share of top-5 chunks in the asked version."""
    groups = {"all": rows}
    for v in sorted({r["version"] for r in rows}):
        groups[f"v{v}"] = [r for r in rows if r["version"] == v]
    head = " | ".join(f"recall@{k}" for k in KS)
    lines = [
        f"{label}",
        f"| subset | n | {head} | top-5 in asked version |",
        "|---" * (3 + len(KS)) + "|",
    ]
    for name, rs in groups.items():
        n = len(rs)
        cells = []
        for k in KS:
            hits = sum(r["rank"] is not None and r["rank"] <= k for r in rs)
            lo, hi = wilson(hits, n)
            cells.append(f"{hits}/{n} ({hits / n:.0%}) [{lo:.2f};{hi:.2f}]")
        right = sum(v == r["version"] for r in rs for v in r["top_versions"])
        total = sum(len(r["top_versions"]) for r in rs)
        lines.append(f"| {name} | {n} | {' | '.join(cells)} | {right / total:.0%} |")
    return "\n".join(lines)


def check(rows: list[dict], baseline: dict) -> tuple[bool, str]:
    """Pass if recall@k has not dropped more than `tolerance` questions below the baseline."""
    k, floor = baseline["k"], baseline["hits"] - baseline["tolerance"]
    hits = sum(r["rank"] is not None and r["rank"] <= k for r in rows)
    ok = hits >= floor
    verdict = "PASS" if ok else "FAIL"
    return (
        ok,
        f"{verdict}: recall@{k} = {hits}/{len(rows)} (baseline {baseline['hits']}, floor {floor})",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--check", action="store_true", help="fail below the recorded baseline")
    args = parser.parse_args()
    baseline = json.loads(BASELINE.read_text())
    if args.check and args.model != baseline["model"]:
        sys.exit(f"baseline is for {baseline['model']}, not {args.model}")

    from sentence_transformers import SentenceTransformer

    chunks = chunk_corpus()
    model = SentenceTransformer(args.model)
    vectors = embed_chunks(chunks, model, args.model)
    rows = evaluate(evalset.load(), chunks, vectors, model, args.model)
    RUNS.parent.mkdir(exist_ok=True)
    with RUNS.open("a") as f:
        for r in rows:
            r = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": args.model, **r}
            f.write(json.dumps(r) + "\n")
    print(report(rows, args.model))
    if args.check:
        ok, message = check(rows, baseline)
        print(f"\n**{message}**")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
