# Palier 3 — A baseline RAG

Goal: the simplest retrieval-augmented system that can be measured end to end, and a first answer
to two questions: does retrieval help, and where does it fail?

**Outcome: 74/98 (76%) correct**, between closed book (49%) and the exact doc passage (87%).
Retrieval is the bottleneck: when the passage holding the answer is retrieved, the generator gets
45/49 right; 20 of the 24 errors happen when it is not. And retrieval ignores the version: for v1
questions, the top-5 chunks are no more often v1 than chance.

## Pipeline

| Step | Module | Choice |
|---|---|---|
| Chunking | `doclab/chunk.py` | Markdown sections (headings outside code blocks, heading path kept), long sections split at blank lines outside code, max 2,000 characters; v1 `{!.tmp_examples/…!}` includes resolved to their code |
| Embedding | `doclab/embed.py` | `sentence-transformers`, cosine similarity as a dot product of normalized vectors (numpy, no vector database); float16 index cached in `runs/index/` |
| Retrieval | `doclab/embed.py` | top-k over **one index holding both versions** (the realistic trap), no filter |
| Generation | `doclab/rag.py` | `qwen3.5:9b` (Ollama), thinking off, temperature 0, palier 1 system prompt; the k chunks (text only, best first, separated by `---`) replace the doc passage of the oracle condition |
| Scoring | `doclab/evalset.py` | negation-aware regex (94% agreement with adjudicated labels, palier 2) |

Every generation writes a full trace to `runs/palier3.jsonl`: retrieved chunks with scores, prompt,
answer, tokens, retrieval and generation latency.

## Chunking

Pydantic docs give **285 chunks for v1 and 806 for v2** (26% / 74%), median 751 characters.
Every one of the 98 evidence passages falls whole inside one chunk (tested).

Kept as known issues:
- 18 chunks exceed 2,000 characters (max 12,063): tables and lists with no blank line, which
  cannot be cut without breaking them.
- `pydantic/1/docs/blog/pydantic-v2.md` is an article about v2 stored in the v1 docs, so its
  chunks carry `version = "1"` wrongly.

## Choosing the embedding model

**Rule fixed before measuring**: candidates must embed at least 95% of chunks without truncation;
among them, the best recall@5 on the 98 questions wins, a gap under 2 questions is a tie, and a tie
goes to `gte-modernbert-base` (no prefix needed). `bge-small` is measured only to see the effect
of truncation.

| Model | Max tokens | Chunks truncated |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 256 | 44.7% |
| `BAAI/bge-small-en-v1.5` | 512 | 15.3% |
| `Alibaba-NLP/gte-modernbert-base` | 8,192 | 0% |
| `nomic-ai/modernbert-embed-base` | 8,192 | 0% |

**Recall@k** = share of questions whose evidence chunk is ranked in the top k (`doclab/recall.py`,
no LLM involved). 95% Wilson intervals.

| Model | recall@1 | recall@5 | recall@10 | Top-5 in asked version (v1 questions) |
|---|---|---|---|---|
| gte-modernbert-base | 21/98 | 42/98 [0.34; 0.53] | 51/98 | 21% |
| **modernbert-embed-base (nomic)** | 26/98 | **49/98** [0.40; 0.60] | 63/98 | 30% |
| bge-small-en-v1.5 | 22/98 | 44/98 [0.35; 0.55] | 55/98 | 35% |

By the rule, **nomic is selected** (7 questions ahead). But a paired test (exact McNemar on the
same 98 questions) finds no significant difference between any two models: gte vs nomic 9 / 16
discordant questions, p = 0.23; gte vs bge 11 / 13, p = 0.84; bge vs nomic 5 / 10, p = 0.30.
The choice is a rule outcome, not evidence that nomic retrieves better. **Lesson: later selection
rules will be based on a paired test, not a raw gap.**

Truncation cost little here: bge-small, which truncates 15% of chunks, scores between the two
others, probably because the evidence often sits at the start of long chunks.

Recall on the evidence passage is a strict measure: other chunks can hold the same answer (see
below, 29/49 correct when the evidence is missed).

### Retrieval ignores the version

For v1 questions, only 21–35% of the top-5 chunks are v1, while v1 makes up 26% of the corpus.
Semantic similarity does not see the version: the trap under study already shows up at retrieval,
before generation. This is the main argument for a version filter (palier 6).

## Generation with k = 5

| Subset | n | Correct | 95% CI | Evidence in context | Prompt tokens (mean) | Latency p50 |
|---|---|---|---|---|---|---|
| all | 98 | **74 (76%)** | [0.66; 0.83] | 49 | 1,734 | 14.5 s |
| v1 | 29 | 18 (62%) | [0.44; 0.77] | 15 | 1,887 | 15.0 s |
| v2 | 69 | 56 (81%) | [0.70; 0.89] | 34 | 1,670 | 14.5 s |

Compared with the palier 1 conditions, same generator and same questions (exact McNemar):

| Condition | Correct | RAG only right | Other only right | p |
|---|---|---|---|---|
| Closed book | 48/98 (49%) | 34 | 8 | < 0.001 |
| **RAG, k = 5** | **74/98 (76%)** | | | |
| Oracle (exact passage) | 85/98 (87%) | 7 | 18 | 0.043 |

Palier 1 reported 44% and 70% for the same answers; they are rescored here with the current
patterns, fixed during palier 2.

### Where it fails

| Evidence in the 5 chunks | Correct |
|---|---|
| yes (49) | 45 (92%), close to the oracle |
| no (49) | 29 (59%), above closed book |

- **Retrieval is the bottleneck**: 20 of 24 errors happen when the evidence is not retrieved.
  When it is, generation almost always succeeds.
- **The version trap is visible**: 62% on v1 against 81% on v2, consistent with a top 5 that is
  mostly v2 for v1 questions.

### Cost

Retrieval adds about 1,600 prompt tokens per question (≈ 10× the oracle prompt) and multiplies
the median latency by 2.4 (14.5 s against 6.0 s). Local prompt processing dominates; this is the
target of palier 7.

## Next

- Palier 4: CI running recall@k on every push.
- Palier 5: error analysis on the 3.4 traces.
- Palier 6: one fix at a time, paired tests: version filter, version shown in the prompt, chunk
  order, hybrid BM25 + dense search, reranking.

## Reproduce

```bash
uv run python -m doclab.embed lengths                       # truncation per model
uv run python -m doclab.recall --model nomic-ai/modernbert-embed-base
uv run python -m doclab.rag run --k 5                       # resumes if interrupted
uv run python -m doclab.rag summary
```
