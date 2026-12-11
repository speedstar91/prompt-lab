"""Loading test cases and prompt files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "=== USER ==="


def cases(split="dev"):
    names = ["dev", "holdout"] if split == "all" else [split]
    out = []
    for n in names:
        out += [json.loads(l) for l in (ROOT / "data" / f"triage_{n}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


def case(case_id):
    return next(c for c in cases("all") if c["id"] == case_id)


def prompt_names():
    return sorted(p.stem for p in (ROOT / "prompts" / "triage").glob("*.txt"))


def load_prompt(name):
    text = (ROOT / "prompts" / "triage" / f"{name}.txt").read_text(encoding="utf-8")
    if MARK not in text:
        raise ValueError(f"prompts/triage/{name}.txt must contain a line that says {MARK}")
    system, user = text.split(MARK, 1)
    return system.strip(), user.strip()


def render(name, email):
    """Return the chat messages for prompt `name` and one email."""
    system, user = load_prompt(name)
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": user.replace("{email}", email)}]
