"""Turn raw rows into evidence: pass rate, strict-valid rate, stability, speed."""
import json
from collections import Counter, defaultdict

from . import data, experiment, viz


def load(prompt=None, model=None, split=None, tag=None):
    rows = []
    for f in sorted(experiment.RESULTS.glob("triage__*.jsonl")):
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    keep = lambda r: all(v is None or r[k] == v for k, v in (("prompt", prompt), ("model", model), ("split", split), ("tag", tag)))
    return [r for r in rows if keep(r)]


def _stability(rows):
    """Per case: share of repeats that gave the most common answer. 1.0 = perfectly repeatable."""
    by_case = defaultdict(list)
    for r in rows:
        # answers that could not be parsed are compared by their text, so chatty prose counts as unstable
        by_case[r["case"]].append(tuple(r["grade"]["answer"]) if r["grade"]["answer"] else ("RAW", r["output"].strip().lower()[:80]))
    shares = [Counter(v).most_common(1)[0][1] / len(v) for v in by_case.values() if len(v) > 1]
    return sum(shares) / len(shares) if shares else None


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["prompt"], r["model"], r["split"], r["tag"])].append(r)
    out = []
    for (p, m, s, t), rs in sorted(groups.items()):
        n, mean = len(rs), lambda f: sum(f(x) for x in rs) / len(rs)
        out.append({"prompt": p, "model": m, "split": s, "tag": t, "n": n,
                    "pass": mean(lambda x: x["grade"]["all_ok"]), "strict": mean(lambda x: x["grade"]["strict_valid"]),
                    "category": mean(lambda x: x["grade"]["category_ok"]), "priority": mean(lambda x: x["grade"]["priority_ok"]),
                    "human": mean(lambda x: x["grade"]["human_ok"]), "stability": _stability(rs),
                    "out_tokens": mean(lambda x: x["out_tokens"]), "wall_s": mean(lambda x: x["wall_s"]), "truncated": mean(lambda x: x["truncated"])})
    return out


def table(summary):
    f = lambda v: "n/a" if v is None else f"{v:.0%}"
    return viz.table(["prompt", "model", "split", "calls", "PASS", "strict JSON", "category", "priority", "human", "stability", "out tok", "sec/call"],
                     [[s["prompt"], s["model"], s["split"], s["n"], f(s["pass"]), f(s["strict"]), f(s["category"]), f(s["priority"]),
                       f(s["human"]), f(s["stability"]), f"{s['out_tokens']:.0f}", f"{s['wall_s']:.1f}"] for s in summary])


def show_failures(rows, n=3, width=160):
    """Print the outputs that failed, grouped by case, so you read the failures instead of trusting the score."""
    bad = [r for r in rows if not r["grade"]["all_ok"]]
    counts = Counter(r["case"] for r in bad)
    gold = {c["id"]: c for c in data.cases("all")}
    for cid, k in counts.most_common(n):
        g = gold[cid]
        print(f"\n[{cid}] failed {k}x | gold: {g['category']}, {g['priority']}, needs_human={g['needs_human']}\n  email: {g['email'][:100]}...")
        ex = next(r for r in bad if r["case"] == cid)
        print("  model said:", ex["output"].strip().replace("\n", " ")[:width], "| parse:", ex["grade"]["parse"])


def markdown(summary):
    f = lambda v: "n/a" if v is None else f"{v:.0%}"
    L = ["| prompt | model | split | calls | PASS | strict JSON | stability | sec/call |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {s['prompt']} | {s['model']} | {s['split']} | {s['n']} | {f(s['pass'])} | {f(s['strict'])} | {f(s['stability'])} | {s['wall_s']:.1f} |" for s in summary]
    return "\n".join(L)


def evidence_pack(rows, path=None):
    path = path or data.ROOT / "reports" / "evidence_pack.md"
    text = ("# Prompt evidence pack\n\nTask: customer-email triage (category, priority, needs_human)\n\n## Results\n\n" + markdown(summarise(rows)) +
            "\n\nPASS = valid bare JSON, correct schema and all three fields right. Stability = share of repeats giving the same answer.\n\n"
            "## My decision (fill in)\n- Chosen prompt and model:\n- Why this over the runner-up (evidence, not opinion):\n"
            "- Dev vs holdout gap, and what it tells me:\n- What still fails, and what I would try next:\n- What I will pin (prompt file, model tag, options) so the result is repeatable:\n")
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
