"""Run prompt versions x models x cases x repeats, grade every output, save raw rows as JSONL."""
import json
import time

from . import data, ollama, scoring, settings

RESULTS = data.ROOT / "results"


def _safe(s):
    return s.replace(":", "-").replace("/", "-")


def path_for(prompt, model, split, tag):
    return RESULTS / f"triage__{prompt}__{_safe(model)}__{split}__{tag or 'default'}.jsonl"


def eta(model, n_calls, options=None, prompt="v2_system_rules"):
    """Time one real call and extrapolate. Returns (seconds_for_batch, one_call_seconds)."""
    c = data.cases("dev")[0]
    r = ollama.chat(model, messages=data.render(prompt, c["email"]), options={**settings.DEFAULT_OPTIONS, **(options or {})})
    return r.wall_s * n_calls, r.wall_s


def run(prompts, models, repeats=3, split="dev", options=None, limit=None, tag="", progress=print):
    """Returns all rows. One file per (prompt, model, split, tag) is written to results/."""
    opts = {**settings.DEFAULT_OPTIONS, **(options or {})}
    cs = data.cases(split)[:limit]
    RESULTS.mkdir(exist_ok=True)
    ollama.require(models)
    rows_all = []
    for model in models:
        for p in prompts:
            rows, t0 = [], time.perf_counter()
            for c in cs:
                msgs = data.render(p, c["email"])
                for rep in range(repeats):
                    r = ollama.chat(model, messages=msgs, options=opts)
                    rows.append({"prompt": p, "model": model, "split": split, "tag": tag or "default", "case": c["id"], "repeat": rep,
                                 "output": r.text, "grade": scoring.grade(c, r.text), "wall_s": round(r.wall_s, 3),
                                 "out_tokens": r.out_tokens, "tok_per_s": round(r.tok_per_s, 1), "truncated": r.truncated, "options": opts})
            path_for(p, model, split, tag).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
            ok = sum(x["grade"]["all_ok"] for x in rows) / len(rows)
            progress(f"  {model:<14} {p:<18} pass={ok:.0%}  ({len(rows)} calls, {time.perf_counter() - t0:.0f}s)")
            rows_all += rows
    return rows_all
