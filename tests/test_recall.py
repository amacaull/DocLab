import numpy as np

from doclab import recall
from doclab.chunk import Chunk


def test_evidence_rows_ignores_whitespace():
    chunks = [
        Chunk("pydantic", "2", "a.md", (), "use  model_dump()\nhere"),
        Chunk("pydantic", "1", "b.md", (), "x"),
    ]
    assert recall.evidence_rows(chunks, "use model_dump() here") == {0}
    assert recall.evidence_rows(chunks, "absent") == set()


def test_rank_of_is_the_best_relevant_position():
    scores = np.array([0.1, 0.9, 0.5, 0.7])  # order: 1, 3, 2, 0
    assert recall.rank_of(scores, {2, 0}) == 3
    assert recall.rank_of(scores, {1}) == 1
    assert recall.rank_of(scores, set()) is None


def test_report_counts_hits_per_k():
    rows = [
        {"id": "a", "version": "2", "version_stated": True, "rank": 1, "top_versions": ["2"] * 5},
        {"id": "b", "version": "1", "version_stated": True, "rank": 7, "top_versions": ["2"] * 5},
    ]
    out = recall.report(rows, "m")
    assert "| all | 2 | 1/2 (50%)" in out and "2/2 (100%)" in out
    assert "| v1 | 1 | 0/1 (0%)" in out
