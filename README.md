# DocLab

Measuring RAG systems and agents that answer questions from versioned technical documentation.

The failure mode under study: **a correct answer for the wrong version** (e.g. `model.dict()` for a
Pydantic v2 user, who should call `model.model_dump()`). Every system is measured on three axes:
correctness, cost (tokens) and latency.

- Tuning corpus: Pydantic v1 → v2
- Held-out corpus: LangChain 0.3 → 1.0 (added at the end, nothing retuned)

## Setup

```bash
uv sync
uv run scripts/fetch_corpus.py           # docs -> corpus/<library>/<version>/, commits pinned in corpus.lock.json
ollama pull qwen3.5:9b                   # local generator
echo 'GROQ_API_KEY=...' > .env           # hosted judge (free tier)
```

## Usage

```bash
uv run python -m doclab.ask --model qwen3.5:9b "How do I convert a model to a dict in Pydantic v2?"
uv run python -m doclab.ask --provider groq --model openai/gpt-oss-120b "..."
uv run python -m doclab.pilot run --models qwen3.5:9b llama3.1:8b   # closed book vs oracle context
uv run python -m doclab.pilot summary
uv run python -m doclab.judge run --model openai/gpt-oss-120b --split dev   # LLM judge vs hand labels (diagnostic)
uv run python -m doclab.judge report
```

## Results

- [Palier 1 — Evaluation set and pilot](docs/palier1.md): on 98 hand-labelled questions, a recent
  local model (qwen3.5:9b) answers 44% correctly closed book and 70% with the exact doc passage.
- [Palier 2 — Can an LLM judge replace the hand labels?](docs/palier2.md): no. Validated against
  blind, adjudicated labels, a 120B judge agrees on 85% (two annotators agree on 85% too), the
  regex on 94%; the regex stays the correctness metric.

## Layout

| Path | Content |
|---|---|
| `corpus.toml` | Documentation sources (repo, ref, paths) |
| `corpus.lock.json` | Exact commit of each source |
| `doclab/` | Library code (LLM client, later retrieval, harness) |
| `eval/` | Hand-labelled questions |
| `scripts/` | One-off scripts (corpus download) |
| `docs/` | Results, one page per palier |
| `corpus/`, `runs/` | Generated, not versioned |
