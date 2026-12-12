"""Hand labels: agreement of the automatic scoring with them, and interactive review.

Usage:
  uv run python -m doclab.labels agreement [--file eval/labels/palier1.jsonl] [--by version|trap]
  uv run python -m doclab.labels review [--all]     # default: only disagreements with the regex
  uv run python -m doclab.labels blind --split test
  uv run python -m doclab.labels adjudicate --split test

A label is first proposed, then confirmed or changed during review (`reviewed` becomes true).
`blind` collects a second, independent label for each answer (in eval/labels/blind/), shown
without the first label, the regex or the judge; `adjudicate` measures the agreement between the
two annotators and settles their disagreements into the main label files.
"""

import argparse
import hashlib
import json
import textwrap
from collections import defaultdict
from pathlib import Path

from doclab import evalset

LABEL_DIR = evalset.ROOT / "eval" / "labels"
LABELS = LABEL_DIR / "palier1.jsonl"
BLIND_DIR = LABEL_DIR / "blind"
RULE = """Correct if (1) the main recommendation (the code, else the recommended approach) works with
the asked version: what it uses for the asked point exists in that version and is used as that
version expects; and (2) nothing it says about the asked point leads to another version's API or
behaviour (a deprecated API of the other version counts) or to another library. Wrong if text and
code contradict each other on the asked point. Mistakes outside the asked point do not count."""


def split_of(question_id: str) -> str:
    """Deterministic split by question, so both contexts of a question stay together."""
    return "test" if int(hashlib.sha1(question_id.encode()).hexdigest(), 16) % 3 == 0 else "dev"


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    """Cohen's kappa between two binary raters."""
    n = len(pairs)
    if n == 0:
        return 0.0
    observed = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def row_key(r: dict) -> tuple:
    return (r["model"], r["context"], r["think"], r["id"])


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def save(path: Path, labels: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels))


def with_regex(labels: list[dict]) -> list[tuple[dict, bool]]:
    questions = {q.id: q for q in evalset.load()}
    return [(r, evalset.score(questions[r["id"]], r["answer"]).correct) for r in labels]


def agreement(path: Path, by: str | None = None) -> str:
    questions = {q.id: q for q in evalset.load()}
    groups = defaultdict(lambda: [0, 0, 0, 0])  # label, regex, agree, n
    fp = fn = 0
    for r, regex in with_regex(load(path)):
        split = str(getattr(questions[r["id"]], by)) if by else ""
        g = groups[(r["model"], r["context"], r["think"], split)]
        g[0] += r["label"]
        g[1] += regex
        g[2] += regex == r["label"]
        g[3] += 1
        fp += regex and not r["label"]
        fn += r["label"] and not regex
    rows = [
        f"| model | context | think | {by or ''} | label | regex | agreement |",
        "|---|---|---|---|---|---|---|",
    ]
    agree = n = 0
    for (model, context, think, split), (lab, reg, ag, k) in sorted(groups.items()):
        rows.append(
            f"| {model} | {context} | {think} | {split} | {lab}/{k} | {reg}/{k} | {ag}/{k} |"
        )
        agree, n = agree + ag, n + k
    rows.append(
        f"\nregex vs labels: {agree}/{n} agree ({agree / n:.0%}), {fp} false +, {fn} false -"
    )
    return "\n".join(rows)


def review(path: Path, everything: bool) -> None:
    labels = load(path)
    questions = {q.id: q for q in evalset.load()}
    todo = [
        i for i, (r, regex) in enumerate(with_regex(labels)) if everything or regex != r["label"]
    ]
    print(f"{len(todo)} answers to review. Keys: Enter = keep, t = correct, f = wrong, q = quit\n")
    for n, i in enumerate(todo, 1):
        r = labels[i]
        q = questions[r["id"]]
        regex = evalset.score(q, r["answer"]).correct
        print("=" * 100)
        print(
            f"[{n}/{len(todo)}] {r['id']} — {r['model']} context={r['context']} think={r['think']}"
        )
        print(f"Q: {q.question}\nExpected: {q.expected}\n")
        print(textwrap.indent(r["answer"], "  | "))
        reviewed = "reviewed" if r["reviewed"] else "not reviewed"
        print(f"\nregex: {regex} | label: {r['label']} ({reviewed}) | note: {r['note']}")
        key = input("> ").strip().lower()
        if key == "q":
            break
        if key in ("t", "f"):
            r["label"] = key == "t"
            note = input("note (Enter = keep): ").strip()
            r["note"] = note or r["note"]
        r["reviewed"] = True
        save(path, labels)


def show(q: evalset.Question, r: dict, header: str) -> None:
    print("=" * 100)
    print(header)
    print(f"Q (user on v{q.version}): {q.question}\nReference: {q.expected}")
    print(f"Doc excerpt: {q.evidence}\n")
    print(textwrap.indent(r["answer"], "  | "))


def label_files() -> list[Path]:
    return sorted(LABEL_DIR.glob("*.jsonl"))


def blind(split: str) -> None:
    """Second annotator: label every answer of the split without seeing any other verdict."""
    questions = {q.id: q for q in evalset.load()}
    BLIND_DIR.mkdir(exist_ok=True)
    todo = []
    for path in label_files():
        out = BLIND_DIR / path.name
        done = {row_key(b) for b in load(out)} if out.exists() else set()
        todo += [
            (out, r) for r in load(path) if split_of(r["id"]) == split and row_key(r) not in done
        ]
    print(f"{len(todo)} answers to label ({split}). Keys: t = correct, f = wrong, q = quit")
    print(f"Rule: {RULE}\n")
    for n, (out, r) in enumerate(todo, 1):
        show(questions[r["id"]], r, f"[{n}/{len(todo)}] {r['id']}")
        key = ""
        while key not in ("t", "f", "q"):
            key = input("> ").strip().lower()
        if key == "q":
            break
        note = input("note (optional): ").strip()
        row = {k: r[k] for k in ("model", "context", "think", "id")}
        row.update(label=key == "t", note=note)
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def pairs(split: str) -> list[tuple[Path, dict, dict]]:
    """(main file, first label row, blind row) for every answer labelled twice."""
    out = []
    for path in label_files():
        second = BLIND_DIR / path.name
        if not second.exists():
            continue
        blind_rows = {row_key(b): b for b in load(second)}
        for r in load(path):
            b = blind_rows.get(row_key(r))
            if b and split_of(r["id"]) == split:
                out.append((path, r, b))
    return out


def adjudicate(split: str) -> None:
    """Agreement between the two annotators, then settle each disagreement."""
    ps = pairs(split)
    first = [b.get("first", r["label"]) for _, r, b in ps]  # first label, before adjudication
    agree = sum(f == b["label"] for f, (_, _, b) in zip(first, ps))
    k = kappa([(f, b["label"]) for f, (_, _, b) in zip(first, ps)])
    print(
        f"annotator agreement ({split}): {agree}/{len(ps)} ({agree / max(len(ps), 1):.0%}), "
        f"kappa {k:.2f}"
    )
    questions = {q.id: q for q in evalset.load()}
    todo = [(p, r, b) for p, r, b in ps if r["label"] != b["label"] and "first" not in b]
    print(f"{len(todo)} disagreements to settle. Keys: 1 = first label, 2 = second, q = quit\n")
    files = {p: load(p) for p in {p for p, _, _ in todo}}
    for n, (path, r, b) in enumerate(todo, 1):
        show(questions[r["id"]], r, f"[{n}/{len(todo)}] {r['id']}")
        print(f"\n1: {r['label']} ({r['note']})\n2: {b['label']} ({b['note']})")
        key = ""
        while key not in ("1", "2", "q"):
            key = input("> ").strip().lower()
        if key == "q":
            break
        rows = files[path]
        main_row = next(x for x in rows if row_key(x) == row_key(r))
        if key == "2":
            main_row.update(label=b["label"], note=b["note"] or main_row["note"])
        main_row["reviewed"] = True
        save(path, rows)
        blind_rows = load(BLIND_DIR / path.name)
        for x in blind_rows:
            if row_key(x) == row_key(r):
                x["first"] = r["label"]  # keep the first label for the agreement figure
        save(BLIND_DIR / path.name, blind_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agreement")
    a.add_argument("--file", type=Path, default=LABELS)
    a.add_argument("--by", choices=["version", "trap", "version_stated"])
    r = sub.add_parser("review")
    r.add_argument("--file", type=Path, default=LABELS)
    r.add_argument("--all", action="store_true", help="review every answer, not only disagreements")
    for name in ("blind", "adjudicate"):
        sub.add_parser(name).add_argument("--split", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    if args.cmd == "agreement":
        print(agreement(args.file, args.by))
    elif args.cmd == "review":
        review(args.file, args.all)
    elif args.cmd == "blind":
        blind(args.split)
    else:
        adjudicate(args.split)


if __name__ == "__main__":
    main()
