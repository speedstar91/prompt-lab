import argparse

from . import data, experiment, ollama, report, settings


def main():
    p = argparse.ArgumentParser(prog="plab", description="Prompt engineering lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="is Ollama running and are the models installed?")
    sub.add_parser("prompts", help="list prompt versions")
    sh = sub.add_parser("show", help="print a prompt file"); sh.add_argument("name")
    r = sub.add_parser("run", help="run prompts x models and grade every output")
    r.add_argument("--prompts", nargs="+", default=["v0_vague", "v1_format", "v2_system_rules", "v3_fewshot"])
    r.add_argument("--models", nargs="+", default=settings.MODELS)
    r.add_argument("--repeats", type=int, default=3); r.add_argument("--split", default="dev", choices=["dev", "holdout"])
    r.add_argument("--limit", type=int, help="only the first N cases"); r.add_argument("--temperature", type=float)
    r.add_argument("--seed", type=int); r.add_argument("--tag", default="")
    rp = sub.add_parser("report", help="summary table from saved results")
    rp.add_argument("--split"); rp.add_argument("--failures", type=int, default=0, help="also show the N most-failed cases")
    a = p.parse_args()

    if a.cmd == "check":
        have = ollama.require(settings.MODELS)
        print("Ollama is running. Installed:", ", ".join(have)); print("Lab models OK:", ", ".join(settings.MODELS))
    elif a.cmd == "prompts":
        print("\n".join(data.prompt_names()))
    elif a.cmd == "show":
        s, u = data.load_prompt(a.name); print("--- SYSTEM ---\n" + (s or "(none)") + "\n--- USER ---\n" + u)
    elif a.cmd == "run":
        opts = {k: v for k, v in (("temperature", a.temperature), ("seed", a.seed)) if v is not None}
        n = len(data.cases(a.split)[:a.limit]) * a.repeats * len(a.prompts) * len(a.models)
        secs, one = experiment.eta(a.models[0], n, opts)
        print(f"{n} calls planned. One call took {one:.1f}s on {a.models[0]}, so expect roughly {secs / 60:.0f}+ min in total (slower models take longer).")
        experiment.run(a.prompts, a.models, a.repeats, a.split, opts, a.limit, a.tag)
        print("\nDone. Now run: python -m plab report")
    elif a.cmd == "report":
        rows = report.load(split=a.split)
        if not rows:
            raise SystemExit("No results yet. Run: python -m plab run")
        print(report.table(report.summarise(rows)))
        if a.failures:
            report.show_failures(rows, a.failures)


try:
    main()
except ollama.OllamaError as e:
    raise SystemExit(f"\nProblem: {e}")
