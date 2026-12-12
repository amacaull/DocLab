"""Split the documentation into chunks for retrieval.

A chunk is a section of a Markdown page (the text under one heading), with its code examples,
plus metadata: library, version, file and the path of headings above it.

Usage: uv run python -m doclab.chunk     # stats for the whole corpus
"""

import re
from dataclasses import dataclass
from pathlib import Path

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
MAX_CHARS = 2000  # a longer section is split at blank lines, never inside a code block
INCLUDE = re.compile(r"\{!\.tmp_examples/([\w-]+)\.md!\}")
HEADING = re.compile(r"^(#{1,6})\s+(.*)")


@dataclass(frozen=True)
class Chunk:
    library: str  # "pydantic"
    version: str  # "1" or "2"
    file: str  # path relative to corpus/, e.g. "pydantic/2/docs/concepts/serialization.md"
    headings: tuple[str, ...]  # e.g. ("Serialization", "Python mode")
    text: str  # the section's content, code blocks included


def resolve_includes(text: str, docs_dir: Path) -> str:
    """v1 pages pull their code examples in with `{!.tmp_examples/NAME.md!}`.
    Replace each one with the content of docs_dir/examples/NAME.py inside a ```py block."""

    def replace(match: re.Match) -> str:
        example = docs_dir / "examples" / f"{match.group(1)}.py"
        if not example.exists():
            return match.group(0)
        return f"```py\n{example.read_text().rstrip()}\n```"

    return INCLUDE.sub(replace, text)


def _add(sections: list, path: tuple[str, ...], lines: list[str]) -> None:
    """Add a section, unless it is empty."""
    body = "\n".join(lines).strip()
    if body:
        sections.append((path, body))


def split_sections(text: str) -> list[tuple[tuple[str, ...], str]]:
    """Split a Markdown page at its headings (#, ##, ###...).
    Returns (heading path, section text) pairs. A line starting with # inside a ``` block is
    code (a comment), not a heading."""
    sections: list[tuple[tuple[str, ...], str]] = []
    stack: list[tuple[int, str]] = []  # (level, title) of the headings above the current line
    lines: list[str] = []  # lines of the current section
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else HEADING.match(line)
        if heading:
            _add(sections, tuple(title for _, title in stack), lines)
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2).strip()))
            lines = []
        else:
            lines.append(line)
    _add(sections, tuple(title for _, title in stack), lines)
    return sections


def split_long(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split a section longer than max_chars at blank lines, never inside a ``` block.
    Pieces may stay longer than max_chars when a single code block is."""
    # 1. Blocks: runs of lines separated by blank lines outside code
    blocks: list[str] = []
    current: list[str] = []
    in_code = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if line.strip() == "" and not in_code:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))

    # 2. Pieces: consecutive blocks packed together up to max_chars
    pieces: list[str] = []
    piece = ""
    for block in blocks:
        if piece and len(piece) + 2 + len(block) > max_chars:
            pieces.append(piece)
            piece = block
        else:
            piece = f"{piece}\n\n{block}" if piece else block
    if piece:
        pieces.append(piece)
    return pieces


def chunk_file(path: Path, corpus: Path = CORPUS) -> list[Chunk]:
    """All the chunks of one Markdown file of the corpus."""
    rel = path.relative_to(corpus)
    library, version = rel.parts[0], rel.parts[1]
    text = path.read_text()
    if version == "1":
        text = resolve_includes(text, corpus / library / version / "docs")
    return [
        Chunk(library, version, str(rel), headings, piece)
        for headings, body in split_sections(text)
        for piece in split_long(body)
    ]


def chunk_corpus(library: str = "pydantic", corpus: Path = CORPUS) -> list[Chunk]:
    """All the chunks of every Markdown file of one library, all versions."""
    return [
        chunk
        for path in sorted((corpus / library).rglob("*.md"))
        for chunk in chunk_file(path, corpus)
    ]


if __name__ == "__main__":
    chunks = chunk_corpus()
    sizes = sorted(len(c.text) for c in chunks)
    for version in sorted({c.version for c in chunks}):
        n = sum(c.version == version for c in chunks)
        print(f"pydantic v{version}: {n} chunks")
    print(f"size: median {sizes[len(sizes) // 2]}, max {sizes[-1]} chars")
