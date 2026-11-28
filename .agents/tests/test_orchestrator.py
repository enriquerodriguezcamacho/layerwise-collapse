"""Tests de la lógica pura del orquestador (sin GitHub ni agentes)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("orchestrator", HERE.parent / "orchestrator.py")
orq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orq)


def issue(n, labels=("queue",), body=""):
    return {"number": n, "title": f"t{n}", "body": body, "labels": [{"name": x} for x in labels]}


def test_parse_deps_spanish_and_english():
    assert orq.parse_deps("bla\nDepende de: #3, #5\n") == [3, 5]
    assert orq.parse_deps("Depends on #7") == [7]
    assert orq.parse_deps(None) == []


def test_pick_next_respects_dependencies_and_order():
    issues = [issue(2, body="Depende de: #1"), issue(1), issue(3)]
    assert orq.pick_next(issues)["number"] == 1
    # si #1 está cerrado (no aparece entre los abiertos), #2 queda libre
    assert orq.pick_next([issue(2, body="Depende de: #1"), issue(3)])["number"] == 2


def test_pick_next_skips_blocked_and_needs_human():
    issues = [issue(1, labels=("queue", "status:needs-human")),
              issue(2, body="Depende de: #1"), issue(4, labels=()), issue(5)]
    assert orq.pick_next(issues)["number"] == 5


def test_pick_next_resumes_in_progress_first():
    issues = [issue(1), issue(9, labels=("queue", "status:in-progress"))]
    assert orq.pick_next(issues)["number"] == 9


def test_pick_next_empty():
    assert orq.pick_next([issue(1, body="Depende de: #2"), issue(2, body="Depende de: #1")]) is None


def test_choose_agent_alternates_and_respects_label():
    assert orq.choose_agent(issue(1), None, "claude") == "claude"
    assert orq.choose_agent(issue(1), "claude", "claude") == "codex"
    assert orq.choose_agent(issue(1), "codex", "claude") == "claude"
    assert orq.choose_agent(issue(1, labels=("queue", "agent:codex")), "codex", "claude") == "codex"


def test_rate_limit_detection():
    assert orq.is_rate_limited("Claude AI usage limit reached|1764370800")
    assert orq.is_rate_limited("ERROR: You've hit your usage limit. Try again later.")
    assert not orq.is_rate_limited("AssertionError: expected 3 got 4")


def test_extract_json_with_fences():
    assert orq.extract_json('```json\n{"verdict": "approve"}\n```') == {"verdict": "approve"}
    assert orq.extract_json("nada") is None


def test_scrubbed_env_keeps_only_requested(monkeypatch):
    monkeypatch.setenv("CODEX_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "y")
    env = orq.scrubbed_env(orq.AGENT_ENV["claude"])
    assert "CODEX_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env          # vacía -> se elimina
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "y"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in orq.scrubbed_env()


def test_prompts_render_without_leftover_placeholders():
    ctx = dict(agent="claude", partner="codex", number=1, title="T", body="B {x} $y", branch="b",
               base="main", done_list="-", git_log="-", test_cmd="pytest", gpu_note="",
               test_log="log", summary="s", pr=2, round=1, diff_path="d", diff_stat="s",
               review="{}")
    for name in ("implement.md", "fix_tests.md", "fix_review.md", "review.md"):
        out = orq.render(name, **ctx)
        assert "$agent" not in out and "$number" not in out


def test_review_schema_is_strict():
    schema = json.loads((HERE.parent / "review.schema.json").read_text())
    def check(s):
        if s.get("type") == "object":
            assert s["additionalProperties"] is False
            assert set(s["required"]) == set(s["properties"])
            for p in s["properties"].values():
                check(p)
        if s.get("type") == "array":
            check(s["items"])
    check(schema)


def test_backlog_dependencies_are_backward_references():
    backlog = json.loads((HERE.parent / "backlog.json").read_text())
    seen = set()
    for item in backlog:
        assert set(item.get("depends_on", [])) <= seen, item["key"]
        assert set(item.get("labels", [])) <= set(orq.LABELS), item["key"]
        seen.add(item["key"])
