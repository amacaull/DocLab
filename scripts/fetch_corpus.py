"""Download the documentation listed in corpus.toml into corpus/<library>/<version>/.

The exact commits are pinned in corpus.lock.json (versioned), so the corpus can be rebuilt
identically. Use --update to move each source to the current head of its ref.

Usage: uv run scripts/fetch_corpus.py [--update] [--library pydantic]
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
LOCK = ROOT / "corpus.lock.json"


def git(*args: str, cwd: Path) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def keep(path: Path, include: list[str]) -> bool:
    return path.suffix in include


def fetch(source: dict, rev: str) -> dict:
    dest = CORPUS / source["library"] / source["version"]
    shutil.rmtree(dest, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        git("init", "-q", cwd=repo)
        git("remote", "add", "origin", f"https://github.com/{source['repo']}", cwd=repo)
        git("sparse-checkout", "set", *source["paths"], cwd=repo)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", rev, cwd=repo)
        git("checkout", "-q", "FETCH_HEAD", cwd=repo)
        sha = git("rev-parse", "HEAD", cwd=repo)
        count = 0
        for base in source["paths"]:
            for f in (repo / base).rglob("*"):
                if f.is_file() and keep(f, source["include"]):
                    target = dest / f.relative_to(repo)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
                    count += 1
    print(f"{source['library']} {source['version']}: {count} files @ {sha[:10]}")
    return {"repo": source["repo"], "ref": source["ref"], "commit": sha, "files": count}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--update", action="store_true", help="ignore the lock, take each ref's head"
    )
    parser.add_argument("--library", help="fetch only this library (the lock keeps the others)")
    args = parser.parse_args()

    sources = tomllib.loads((ROOT / "corpus.toml").read_text())["source"]
    if args.library:
        sources = [s for s in sources if s["library"] == args.library]
    lock = json.loads(LOCK.read_text()) if LOCK.exists() and not args.update else {}
    new_lock = dict(lock)
    for source in sources:
        key = f"{source['library']}/{source['version']}"
        pinned = lock.get(key, {})
        rev = pinned["commit"] if pinned.get("ref") == source["ref"] else source["ref"]
        new_lock[key] = fetch(source, rev)
    LOCK.write_text(json.dumps(new_lock, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
