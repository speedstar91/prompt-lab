"""Deterministic grading of triage outputs against the gold labels."""
import json
import re

CATS = {"billing", "technical", "account", "other"}
PRIOS = {"P1", "P2", "P3"}
KEYS = {"category", "priority", "needs_human"}


def parse(output):
    """Return (data, strict, how). strict=True only if the whole output is a bare JSON object (no repair needed)."""
    text = output.strip()
    try:
        d = json.loads(text)
        if isinstance(d, dict):
            return d, True, "clean"
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    how = "fenced"
    if not m:
        m, how = re.search(r"\{.*\}", text, re.S), "chatty"
    if m:
        try:
            d = json.loads(m.group(1) if how == "fenced" else m.group(0))
            if isinstance(d, dict):
                return d, False, how
        except json.JSONDecodeError:
            pass
    return None, False, "none"


def _n(v):
    return str(v).strip().lower()


def grade(case, output):
    d, strict, how = parse(output)
    g = {"strict_valid": strict, "parse": how, "schema_ok": False, "category_ok": False, "priority_ok": False,
         "human_ok": False, "all_ok": False, "answer": None}
    if d is None:
        return g
    g["schema_ok"] = (set(d) == KEYS and d.get("category") in CATS and d.get("priority") in PRIOS
                      and isinstance(d.get("needs_human"), bool))
    g["category_ok"] = _n(d.get("category")) == case["category"]
    g["priority_ok"] = _n(d.get("priority")) == case["priority"].lower()
    g["human_ok"] = _n(d.get("needs_human")) == str(case["needs_human"]).lower()
    g["answer"] = (_n(d.get("category")), _n(d.get("priority")), _n(d.get("needs_human")))
    g["all_ok"] = strict and g["schema_ok"] and g["category_ok"] and g["priority_ok"] and g["human_ok"]
    return g
