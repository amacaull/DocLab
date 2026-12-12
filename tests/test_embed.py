from doclab import embed
from doclab.chunk import Chunk


def fake_tokenizer(text):
    return {"input_ids": text.split()}


def test_token_lengths_counts_what_the_tokenizer_returns():
    chunks = [
        Chunk("pydantic", "2", "a.md", (), "one two three"),
        Chunk("pydantic", "1", "b.md", (), "x"),
    ]
    assert embed.token_lengths(chunks, fake_tokenizer) == [3, 1]


class FakeModel:
    """Deterministic 'embedding': counts of a, b, c in the text, then normalised."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings, **kwargs):
        import numpy as np

        self.calls += 1
        if isinstance(texts, str):  # like the real model: one text gives one vector
            return self.encode([texts], normalize_embeddings)[0]
        v = np.array([[t.count("a"), t.count("b"), t.count("c") + 1] for t in texts], float)
        return v / np.linalg.norm(v, axis=1, keepdims=True) if normalize_embeddings else v


def test_embed_chunks_rows_are_unit_vectors_and_cached(tmp_path):
    import numpy as np

    chunks = [Chunk("pydantic", "2", "a.md", (), t) for t in ["aaa", "bb", "abc"]]
    model = FakeModel()
    name = "Alibaba-NLP/gte-modernbert-base"
    v = embed.embed_chunks(chunks, model, name, index_dir=tmp_path)
    assert v.shape == (3, 3)
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    again = embed.embed_chunks(chunks, model, name, index_dir=tmp_path)
    assert model.calls == 1 and np.array_equal(v, again)  # second call read the cache
    other = chunks[:2]
    embed.embed_chunks(other, model, name, index_dir=tmp_path)
    assert model.calls == 2  # different chunks, different cache file


def test_search_returns_closest_chunks_best_first(tmp_path):
    chunks = [Chunk("pydantic", "2", f"{t}.md", (), t) for t in ["aaaa", "bbbb", "aab"]]
    model = FakeModel()
    name = "Alibaba-NLP/gte-modernbert-base"
    vectors = embed.embed_chunks(chunks, model, name, index_dir=tmp_path)
    results = embed.search("aaa", chunks, vectors, model, name, k=2)
    assert [c.text for _, c in results] == ["aaaa", "aab"]
    assert results[0][0] >= results[1][0]
