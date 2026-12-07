import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("fetch_corpus", ROOT / "scripts/fetch_corpus.py")
fetch_corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_corpus)


def test_keep_filters_by_extension():
    assert fetch_corpus.keep(Path("a/b.md"), [".md"])
    assert not fetch_corpus.keep(Path("a/b.png"), [".md"])


def test_corpus_sources_are_complete():
    sources = tomllib.loads((ROOT / "corpus.toml").read_text())["source"]
    keys = {"library", "version", "repo", "ref", "paths", "include"}
    assert all(keys <= s.keys() for s in sources)
    assert len({(s["library"], s["version"]) for s in sources}) == len(sources)
