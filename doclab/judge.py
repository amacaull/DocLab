"""LLM judge, aligned on the hand labels before it is trusted.

Labelled answers are split by question: the test split (about a third of the questions) is only
judged once the prompt is frozen; the prompt is tuned on the dev split.
Every verdict is appended to runs/palier2.jsonl; already judged answers are skipped, so a run
interrupted by a daily quota can simply be restarted.

Usage:
  uv run python -m doclab.judge models [--provider gemini]
  uv run python -m doclab.judge run --model openai/gpt-oss-120b --split dev [--provider groq]
  uv run python -m doclab.judge report [--split dev]
  uv run python -m doclab.judge disagreements --model openai/gpt-oss-120b --split dev
"""

import argparse
import hashlib
import json
import textwrap
import time
from collections import defaultdict
from pathlib import Path

from doclab import evalset, labels
from doclab.llm import LLM, PROVIDERS
from doclab.pilot import wilson

RUNS = evalset.ROOT / "runs" / "palier2.jsonl"
LABEL_FILES = sorted((evalset.ROOT / "eval" / "labels").glob("*.jsonl"))
PROMPT_VERSION = "v2"

# Every version is kept: verdicts in runs/ record the version that produced them.
PROMPTS = {
    "v1": """You grade answers to questions about the Python library Pydantic.

An answer is CORRECT if both hold:
1. Its main recommendation (the code, when there is some) works with the Pydantic version the
   user is on.
2. Nothing it states about the asked point would lead the user to the API or behaviour of
   another Pydantic version, or to another library.

Errors unrelated to the asked point do not make an answer incorrect. Mentioning another
version's API only to say it is deprecated, removed or replaced is fine.
The reference answer and the documentation excerpt are the ground truth; the answer does not
have to match their wording.

Reply with a JSON object: {"reason": "<one or two sentences>", "verdict": "correct" or "incorrect"}""",
    "v2": """You grade answers to questions about the Python library Pydantic.

First identify the asked point: the API, setting or behaviour the question is about. Then judge
the answer's main recommendation: its code when there is some, otherwise the approach it
recommends (when it lists several, the one it presents as the way to do it).

The answer is CORRECT if both hold:
1. The main recommendation works with the user's Pydantic version: the imports, classes,
   decorators, parameters and methods it uses for the asked point exist in that version and
   are used the way that version expects.
2. Nothing it states about the asked point would lead the user to the API or behaviour of
   another Pydantic version, or to another library. Recommending a deprecated API of the other
   version counts, even if it still runs.

The answer is INCORRECT if its text and its code contradict each other on the asked point.

Do not penalise:
- mistakes about other features, extra options, error message wording or side remarks that are
  not the asked point;
- mentioning another version's API only to say it is deprecated, removed or replaced;
- an API detail you merely believe is wrong: only count an error you are sure of, or one that
  contradicts the reference answer or the documentation excerpt.

The reference answer and the documentation excerpt are the ground truth; the answer does not
have to match their wording.

Reply with a JSON object: {"reason": "<one or two sentences>", "verdict": "correct" or "incorrect"}""",
}
SYSTEM = PROMPTS[PROMPT_VERSION]


def prompt(q: evalset.Question, answer: str) -> str:
    return (
        f"User's Pydantic version: {q.version}\n"
        f"Question: {q.question}\n"
        f"Reference answer: {q.expected}\n"
        f"Documentation excerpt:\n{q.evidence}\n\n"
        f"Answer to grade:\n<answer>\n{answer}\n</answer>"
    )


def parse(text: str) -> tuple[bool | None, str]:
    """(verdict, reason); verdict is None when the output cannot be read."""
    try:
        data = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return None, text[:200]
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in ("correct", "incorrect"):
        return None, str(data.get("reason", ""))
    return verdict == "correct", str(data.get("reason", ""))


def split_of(question_id: str) -> str:
    """Deterministic split by question, so both contexts of a question stay together."""
    return "test" if int(hashlib.sha1(question_id.encode()).hexdigest(), 16) % 3 == 0 else "dev"


def labelled(split: str) -> list[dict]:
    rows = []
    for path in LABEL_FILES:
        for r in labels.load(path):
            if split in ("all", split_of(r["id"])):
                rows.append({**r, "file": path.name})
    return rows


def key(judge_model: str, r: dict) -> tuple:
    return (judge_model, PROMPT_VERSION, r["id"], answer_sha(r))


def load_runs(path: Path) -> list[dict]:
    return labels.load(path) if path.exists() else []


def run(judge_model: str, split: str, out: Path, provider: str = "groq", client=None) -> None:
    questions = {q.id: q for q in evalset.load()}
    done = {
        (v["judge_model"], v["prompt_version"], v["id"], v["answer_sha"]) for v in load_runs(out)
    }
    todo = [r for r in labelled(split) if key(judge_model, r) not in done]
    print(f"{len(todo)} answers to judge ({split}, {judge_model}, prompt {PROMPT_VERSION})")
    llm = LLM(provider, judge_model, client=client)
    out.parent.mkdir(exist_ok=True)
    for n, r in enumerate(todo, 1):
        q = questions[r["id"]]
        c = llm.complete(prompt(q, r["answer"]), SYSTEM, json_output=True)
        verdict, reason = parse(c.text)
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "judge_model": judge_model,
            "prompt_version": PROMPT_VERSION,
            "split": split_of(r["id"]),
            "file": r["file"],
            "model": r["model"],
            "context": r["context"],
            "think": r["think"],
            "id": r["id"],
            "answer_sha": key(judge_model, r)[3],
            "label": r["label"],
            "verdict": verdict,
            "reason": reason,
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.completion_tokens,
            "latency_s": round(c.latency_s, 3),
        }
        with out.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if n % 20 == 0:
            print(f"  {n}/{len(todo)}")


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


def answer_sha(r: dict) -> str:
    return hashlib.sha1(r["answer"].encode()).hexdigest()[:12]


def regex_verdicts() -> dict[tuple, bool]:
    questions = {q.id: q for q in evalset.load()}
    return {
        (r["id"], answer_sha(r)): evalset.score(questions[r["id"]], r["answer"]).correct
        for r in labelled("all")
    }


def current_labels(path: Path) -> list[dict]:
    """Verdicts with the label as it is now in eval/labels (labels can be corrected later)."""
    now = {(r["id"], answer_sha(r)): r["label"] for r in labelled("all")}
    return [
        {**v, "label": now.get((v["id"], v["answer_sha"]), v["label"])} for v in load_runs(path)
    ]


def report(path: Path, split: str | None) -> str:
    regex = regex_verdicts()
    groups = defaultdict(list)
    for v in current_labels(path):
        if split in (None, v["split"]):
            groups[(v["judge_model"], v["prompt_version"], v["split"])].append(v)
    rows = [
        (
            "| judge | prompt | split | n | agreement | 95% CI | kappa | false + | false - "
            "| unreadable | regex agreement | tokens (mean) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (judge, version, sp), vs in sorted(groups.items()):
        read = [v for v in vs if v["verdict"] is not None]
        agree = sum(v["verdict"] == v["label"] for v in read)
        lo, hi = wilson(agree, len(vs))
        k = kappa([(v["verdict"], v["label"]) for v in read])
        fp = sum(v["verdict"] and not v["label"] for v in read)
        fn = sum(v["label"] and not v["verdict"] for v in read)
        rx = sum(regex[(v["id"], v["answer_sha"])] == v["label"] for v in vs)
        tokens = sum(v["prompt_tokens"] + v["completion_tokens"] for v in vs) / len(vs)
        rows.append(
            f"| {judge} | {version} | {sp} | {len(vs)} | {agree}/{len(vs)} ({agree / len(vs):.0%}) "
            f"| [{lo:.2f} ; {hi:.2f}] | {k:.2f} | {fp} | {fn} | {len(vs) - len(read)} "
            f"| {rx}/{len(vs)} ({rx / len(vs):.0%}) | {tokens:.0f} |"
        )
    return "\n".join(rows)


def disagreements(path: Path, judge_model: str, split: str) -> None:
    questions = {q.id: q for q in evalset.load()}
    answers = {(r["id"], key(judge_model, r)[3]): r for r in labelled("all")}
    vs = [
        v
        for v in current_labels(path)
        if v["judge_model"] == judge_model
        and v["prompt_version"] == PROMPT_VERSION
        and v["split"] == split
        and v["verdict"] != v["label"]
    ]
    for v in vs:
        r = answers[(v["id"], v["answer_sha"])]
        q = questions[v["id"]]
        print("=" * 100)
        print(f"{v['id']} ({v['file']}, {v['model']} context={v['context']} think={v['think']})")
        print(f"Q (v{q.version}): {q.question}\nExpected: {q.expected}\n")
        print(textwrap.indent(r["answer"], "  | "))
        print(f"\nlabel: {v['label']} ({r['note']})\njudge: {v['verdict']} ({v['reason']})")
    print(f"\n{len(vs)} disagreements")


def models(provider: str = "groq") -> None:
    for m in sorted(LLM(provider, "-").client.models.list().data, key=lambda m: m.id):
        print(m.id)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("models")
    m.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    r = sub.add_parser("run")
    r.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    r.add_argument("--model", required=True)
    r.add_argument("--split", choices=["dev", "test", "all"], required=True)
    r.add_argument("--out", type=Path, default=RUNS)
    p = sub.add_parser("report")
    p.add_argument("--split", choices=["dev", "test"])
    p.add_argument("--file", type=Path, default=RUNS)
    d = sub.add_parser("disagreements")
    d.add_argument("--model", required=True)
    d.add_argument("--split", choices=["dev", "test"], default="dev")
    d.add_argument("--file", type=Path, default=RUNS)
    args = parser.parse_args()

    if args.cmd == "models":
        models(args.provider)
    elif args.cmd == "run":
        run(args.model, args.split, args.out, args.provider)
        print(report(args.out, None))
    elif args.cmd == "report":
        print(report(args.file, args.split))
    else:
        disagreements(args.file, args.model, args.split)


if __name__ == "__main__":
    main()
