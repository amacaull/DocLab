import json

from doclab import rag
from doclab.chunk import Chunk


def test_build_prompt_keeps_chunk_order_and_question():
    chunks = [
        Chunk("pydantic", "2", "a.md", (), "first"),
        Chunk("pydantic", "1", "b.md", (), "second"),
    ]
    p = rag.build_prompt("How?", chunks)
    assert p.index("first") < p.index("second") < p.index("Question: How?")


def test_mcnemar_counts_only_discordant_pairs():
    a = {"q1": True, "q2": True, "q3": False, "q4": True}
    b = {"q1": True, "q2": False, "q3": False, "q4": False, "q5": True}  # q5 not in a: ignored
    only_a, only_b, p = rag.mcnemar(a, b)
    assert (only_a, only_b) == (2, 0)
    assert p == 0.5  # 2 * (1/2)**2


def test_mcnemar_without_discordance_is_not_significant():
    a = {"q1": True, "q2": False}
    assert rag.mcnemar(a, dict(a)) == (0, 0, 1.0)


def test_done_ids_only_matches_the_same_settings(tmp_path):
    path = tmp_path / "runs.jsonl"
    rows = [
        {"step": "3.4", "k": 5, "llm": "m", "embed_model": "e", "id": "a"},
        {"step": "3.4", "k": 3, "llm": "m", "embed_model": "e", "id": "b"},
        {"model": "e", "id": "c", "rank": 1},  # a recall row
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert rag.done_ids(path, 5, "m", "e") == {"a"}
