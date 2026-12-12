"""Embeddings and vector search over the documentation chunks.

Usage:
  uv run python -m doclab.embed lengths [--model NAME]
  uv run python -m doclab.embed index [--model NAME]
  uv run python -m doclab.embed search "question" [--k 5] [--model NAME]
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from doclab.chunk import Chunk, chunk_corpus

MODEL = "Alibaba-NLP/gte-modernbert-base"
INDEX_DIR = Path(__file__).resolve().parent.parent / "runs" / "index"

# Text some models expect in front of queries and documents (see each model card).
PREFIXES = {
    "BAAI/bge-small-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ",
        "doc": "",
    },
    "Alibaba-NLP/gte-modernbert-base": {"query": "", "doc": ""},
    "nomic-ai/modernbert-embed-base": {"query": "search_query: ", "doc": "search_document: "},
}


def token_lengths(chunks: list[Chunk], tokenizer) -> list[int]:
    """Number of tokens of each chunk's text, as the embedding model will see it."""
    return [len(tokenizer(c.text)["input_ids"]) for c in chunks]


def corpus_key(chunks: list[Chunk], model_name: str) -> str:
    """Fingerprint of the model and of every chunk text, in order."""
    h = hashlib.sha1(model_name.encode())
    for c in chunks:
        h.update(c.text.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def embed_chunks(chunks: list[Chunk], model, model_name: str, index_dir: Path = INDEX_DIR):
    """One unit-length vector per chunk (row i = chunks[i]), cached on disk."""
    path = index_dir / f"{corpus_key(chunks, model_name)}.npy"
    if path.exists():
        return np.load(path)
    prefix = PREFIXES[model_name]["doc"]
    vectors = model.encode(
        [prefix + c.text for c in chunks],
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def search(query: str, chunks: list[Chunk], vectors, model, model_name: str, k: int = 5):
    """The k chunks closest to the query: list of (cosine similarity, chunk), best first."""
    assert len(vectors) == len(chunks), "index and chunks are out of sync"
    q = model.encode(
        PREFIXES[model_name]["query"] + query, normalize_embeddings=True, convert_to_numpy=True
    )
    scores = vectors @ q
    top = np.argsort(-scores, kind="stable")[:k]
    return [(float(scores[i]), chunks[i]) for i in top]


def lengths_report(model_name: str) -> str:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    limit = model.max_seq_length
    lengths = sorted(token_lengths(chunk_corpus(), model.tokenizer))
    over = sum(n > limit for n in lengths)
    return (
        f"{model_name}: limit {limit} tokens, {model.get_embedding_dimension()} dims\n"
        f"chunks: {len(lengths)}, tokens median {lengths[len(lengths) // 2]}, "
        f"p95 {lengths[int(len(lengths) * 0.95)]}, max {lengths[-1]}\n"
        f"truncated: {over}/{len(lengths)} ({over / len(lengths):.1%})"
    )


def index_report(model_name: str) -> str:
    from sentence_transformers import SentenceTransformer

    chunks = chunk_corpus()
    model = SentenceTransformer(model_name)
    start = time.perf_counter()
    vectors = embed_chunks(chunks, model, model_name)
    seconds = time.perf_counter() - start
    norms = np.linalg.norm(vectors, axis=1)
    return (
        f"{model_name}: matrix {vectors.shape}, {vectors.dtype}, {seconds:.1f}s\n"
        f"norms min {norms.min():.4f} max {norms.max():.4f}"
    )


def search_report(query: str, k: int, model_name: str) -> str:
    from sentence_transformers import SentenceTransformer

    chunks = chunk_corpus()
    model = SentenceTransformer(model_name)
    vectors = embed_chunks(chunks, model, model_name)
    lines = []
    for score, c in search(query, chunks, vectors, model, model_name, k):
        where = " > ".join(c.headings) or "(intro)"
        lines.append(f"{score:.3f}  v{c.version}  {c.file}  [{where}]")
        lines.append("       " + c.text[:150].replace("\n", " "))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    lengths = sub.add_parser("lengths")
    lengths.add_argument("--model", default=MODEL)
    index = sub.add_parser("index")
    index.add_argument("--model", default=MODEL)
    find = sub.add_parser("search")
    find.add_argument("query")
    find.add_argument("--k", type=int, default=5)
    find.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if args.cmd == "lengths":
        print(lengths_report(args.model))
    elif args.cmd == "index":
        print(index_report(args.model))
    else:
        print(search_report(args.query, args.k, args.model))


if __name__ == "__main__":
    main()
