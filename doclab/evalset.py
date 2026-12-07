"""Load, check and score the hand-labelled evaluation set."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.jsonl"
CORPUS = ROOT / "corpus"
TRAPS = {"renamed", "removed", "behavior", "new"}


@dataclass(frozen=True)
class Question:
    id: str
    library: str
    version: str
    version_stated: bool
    question: str
    expected: str
    must_contain: list[str]
    must_not_contain: list[str]
    evidence: str
    source_file: str
    trap: str


@dataclass(frozen=True)
class Score:
    correct: bool
    missing: list[str]  # must_contain patterns not found
    forbidden: list[str]  # must_not_contain patterns found


def load(path: Path = QUESTIONS) -> list[Question]:
    questions = [Question(**json.loads(line)) for line in path.read_text().splitlines() if line]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    for q in questions:
        if q.trap not in TRAPS:
            raise ValueError(f"{q.id}: unknown trap {q.trap!r}")
        for pattern in q.must_contain + q.must_not_contain:
            re.compile(pattern)
    return questions


def normalize(text: str) -> str:
    return " ".join(text.split())


def evidence_found(q: Question, corpus: Path = CORPUS) -> bool:
    """True if the evidence appears in its source file (whitespace-insensitive)."""
    return normalize(q.evidence) in normalize((corpus / q.source_file).read_text())


# A prose sentence with one of these cues talks about the old API instead of recommending it.
NEGATION = re.compile(
    r"deprecat|removed|replac|instead of|no longer|older|earlier|legacy|previous|obsolete"
    r"|should not be used|\bv1\b",
    re.IGNORECASE,
)
CODE_BLOCK = re.compile(r"(```.*?```)", re.DOTALL)


def without_negations(answer: str) -> str:
    """Drop prose sentences that mention an API only to say it is outdated; keep code blocks."""
    kept = []
    for part in CODE_BLOCK.split(answer):
        if part.startswith("```"):
            kept.append(part)
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n", part)
        kept.extend(s for s in sentences if not NEGATION.search(s))
    return "\n".join(kept)


def score(q: Question, answer: str) -> Score:
    missing = [p for p in q.must_contain if not re.search(p, answer)]
    recommended = without_negations(answer)
    forbidden = [p for p in q.must_not_contain if re.search(p, recommended)]
    return Score(correct=not missing and not forbidden, missing=missing, forbidden=forbidden)
