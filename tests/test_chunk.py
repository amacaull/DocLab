import pytest

from doclab import chunk, evalset

PAGE = """Intro text.

## First section

Some text.

```py
# a comment, not a heading
x = 1
```

### Sub section

More text.

## Second section

End.
"""


def test_split_sections_follows_headings_outside_code():
    sections = chunk.split_sections(PAGE)
    paths = [path for path, _ in sections]
    assert paths == [(), ("First section",), ("First section", "Sub section"), ("Second section",)]
    first = dict(sections)[("First section",)]
    assert "# a comment, not a heading" in first and "x = 1" in first


def test_split_long_never_cuts_a_code_block():
    code = "```py\n" + "\n\n".join(f"line_{i} = {i}" for i in range(50)) + "\n```"
    text = "para one\n\n" + code + "\n\npara two"
    pieces = chunk.split_long(text, max_chars=100)
    assert any(code in p for p in pieces)
    assert all(p.count("```") % 2 == 0 for p in pieces)


def test_resolve_includes(tmp_path):
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "demo.py").write_text("print('hi')\n")
    out = chunk.resolve_includes("Example:\n\n{!.tmp_examples/demo.md!}\n", tmp_path)
    assert "print('hi')" in out and "```py" in out and "{!" not in out


@pytest.mark.skipif(not chunk.CORPUS.exists(), reason="corpus not fetched")
def test_every_evidence_lands_whole_in_one_chunk():
    """If chunking cuts an evidence passage, retrieval can never find it."""
    chunks = chunk.chunk_corpus()
    texts = [evalset.normalize(c.text) for c in chunks]
    missing = [
        q.id for q in evalset.load() if not any(evalset.normalize(q.evidence) in t for t in texts)
    ]
    assert missing == []


@pytest.mark.skipif(not chunk.CORPUS.exists(), reason="corpus not fetched")
def test_chunks_carry_their_version():
    chunks = chunk.chunk_corpus()
    assert {c.version for c in chunks} == {"1", "2"}
    assert all(c.file.startswith(f"pydantic/{c.version}/") for c in chunks)
