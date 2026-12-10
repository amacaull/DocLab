"""Hand labels: agreement of the automatic scoring with them, and interactive review.

Usage:
  uv run python -m doclab.labels agreement [--file eval/labels/palier1.jsonl] [--by version|trap]
  uv run python -m doclab.labels review [--all]     # default: only disagreements with the regex

A label is first proposed, then confirmed or changed during review (`reviewed` becomes true).
"""

import argparse
import json
import textwrap
from collections import defaultdict
from pathlib import Path

from doclab import evalset

LABELS = evalset.ROOT / "eval" / "labels" / "palier1.jsonl"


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


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agreement")
    a.add_argument("--file", type=Path, default=LABELS)
    a.add_argument("--by", choices=["version", "trap", "version_stated"])
    r = sub.add_parser("review")
    r.add_argument("--file", type=Path, default=LABELS)
    r.add_argument("--all", action="store_true", help="review every answer, not only disagreements")
    args = parser.parse_args()
    if args.cmd == "agreement":
        print(agreement(args.file, args.by))
    else:
        review(args.file, args.all)


if __name__ == "__main__":
    main()
