from plab import data, experiment, ollama, report, scoring


def test_scoring_clean_json_passes():
    c = data.case("d2")
    g = scoring.grade(c, '{"category": "billing", "priority": "P2", "needs_human": false}')
    assert g["all_ok"] and g["strict_valid"] and g["schema_ok"]


def test_scoring_distinguishes_repair_from_clean():
    c = data.case("d2")
    fenced = scoring.grade(c, '```json\n{"category": "billing", "priority": "P2", "needs_human": false}\n```')
    assert fenced["parse"] == "fenced" and not fenced["strict_valid"] and not fenced["all_ok"] and fenced["category_ok"]
    assert scoring.grade(c, "I think it is billing.")["parse"] == "none"


def test_scoring_schema_is_strict():
    c = data.case("d2")
    assert not scoring.grade(c, '{"category": "billing", "priority": "P2", "needs_human": "false"}')["schema_ok"]
    assert not scoring.grade(c, '{"category": "billing", "priority": "P2", "needs_human": false, "why": "x"}')["schema_ok"]


def test_prompt_rendering():
    m = data.render("v2_system_rules", "HELLO")
    assert m[0]["role"] == "system" and "<email>\nHELLO\n</email>" in m[1]["content"]
    assert data.render("v0_vague", "HELLO")[0]["role"] == "user"


def test_client_reports_timings_and_ttft():
    r = ollama.chat("llama3.2:3b", user="hi", options={"num_predict": 50})
    assert r.out_tokens > 0 and r.gen_s > 0 and r.tok_per_s > 0
    s = ollama.stream("llama3.2:3b", user="hi")
    assert s.ttft_s is not None and s.text


def test_require_gives_helpful_error():
    try:
        ollama.require(["nope:1b"])
        assert False
    except ollama.OllamaError as e:
        assert "ollama pull" in str(e)


def test_unload_and_running():
    ollama.chat("qwen2.5:7b", user="hi")
    assert "qwen2.5:7b" in ollama.running()
    ollama.unload("qwen2.5:7b")
    assert "qwen2.5:7b" not in ollama.running()


def test_experiment_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "RESULTS", tmp_path)
    rows = experiment.run(["v0_vague", "v2_system_rules"], ["llama3.2:3b"], repeats=2, limit=3, progress=lambda *_: None)
    assert len(rows) == 12
    s = {x["prompt"]: x for x in report.summarise(rows)}
    assert s["v0_vague"]["pass"] == 0 and s["v2_system_rules"]["strict"] == 1.0
    assert "PASS" in report.table(report.summarise(rows))
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
    assert report.evidence_pack(rows, tmp_path / "e.md").exists()
