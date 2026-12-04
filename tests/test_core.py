"""Tests for agent.core: config, budget, parsing, and the free static checks."""
from __future__ import annotations

import time

import pytest

from agent.core import (
    Budget,
    Config,
    FakeLLM,
    Reply,
    check_text,
    error_count,
    extract_json,
    parse_files,
    render_files,
    safe_path,
    static_check,
)

# ---------------------------------------------------------------- Budget

def test_budget_tracks_tokens_and_calls(cfg: Config) -> None:
    b = Budget(cfg)
    assert b.summary() == {"tokens": 0, "calls": 0, "seconds": pytest.approx(0, abs=1)}
    b.add("m", {"in": 100, "out": 50}, stage="research")
    b.add("m", {"in": 10, "out": 5}, stage="design")
    assert b.tokens == 165
    assert b.summary()["calls"] == 2


def test_budget_exhausted_on_tokens(cfg: Config) -> None:
    cfg.max_total_tokens = 1000
    b = Budget(cfg)
    b.add("m", {"in": 900, "out": 0})
    assert not b.exhausted()
    # reserve of 0.15 lowers the effective limit to 850, so 900 now exceeds it
    assert b.exhausted(reserve_frac=0.15)
    b.add("m", {"in": 200, "out": 0})
    assert b.exhausted()


def test_budget_exhausted_on_runtime(cfg: Config) -> None:
    cfg.max_runtime_s = 0
    b = Budget(cfg)
    time.sleep(0.01)
    assert b.exhausted()


# ---------------------------------------------------------------- safe_path

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("main.py", "main.py"),
        ("/abs/path.py", "abs/path.py"),
        ("a\\b.py", "a/b.py"),
        ("  spaced.py  ", "spaced.py"),
    ],
)
def test_safe_path_accepts_and_normalizes(raw: str, expected: str) -> None:
    assert safe_path(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "..", "../evil", "a/../../b", "foo//bar"])
def test_safe_path_rejects_traversal_and_empty(raw: str) -> None:
    assert safe_path(raw) is None


# ---------------------------------------------------------------- parse / render

def test_parse_files_roundtrip() -> None:
    text = (
        "=== FILE: main.py ===\n"
        "print('hi')\n"
        "=== END ===\n"
        "=== FILE: notes/README.md ===\n"
        "# hello\n"
        "=== END ==="
    )
    files = parse_files(text)
    assert set(files) == {"main.py", "notes/README.md"}
    assert files["main.py"] == "print('hi')\n"
    assert files["notes/README.md"] == "# hello\n"


def test_parse_files_drops_unsafe_paths() -> None:
    text = "=== FILE: ../escape.py ===\nx = 1\n=== END ==="
    assert parse_files(text) == {}


def test_parse_files_ignores_prose_outside_blocks() -> None:
    text = "here is your code:\n=== FILE: a.py ===\nx=1\n=== END ===\nthanks!"
    assert set(parse_files(text)) == {"a.py"}


def test_render_files_roundtrips_through_parse() -> None:
    files = {"a.py": "x = 1\n", "b.txt": "hello\n"}
    assert parse_files(render_files(files)) == files


def test_render_files_truncates_over_limit() -> None:
    files = {"a.py": "x = 1\n", "big.py": "y = 2\n" * 500}
    rendered = render_files(files, limit=60)
    assert "[truncated for length]" in rendered


# ---------------------------------------------------------------- extract_json

def test_extract_json_finds_embedded_object() -> None:
    assert extract_json('noise {"a": 1} tail', {}) == {"a": 1}


def test_extract_json_returns_default_on_garbage() -> None:
    sentinel = {"default": True}
    assert extract_json("no json here", sentinel) is sentinel
    assert extract_json("{not valid}", sentinel) is sentinel


# ---------------------------------------------------------------- static_check

def test_static_check_flags_python_syntax_error() -> None:
    report = static_check({"bad.py": "def f(:\n    pass\n"})
    assert error_count(report) == 1
    assert "syntax error" in report["bad.py"]["errors"][0]


def test_static_check_passes_valid_python() -> None:
    assert static_check({"ok.py": "x = 1\n"}) == {}


def test_static_check_flags_invalid_json() -> None:
    report = static_check({"data.json": "{bad}"})
    assert error_count(report) == 1


def test_static_check_flags_unbalanced_brackets() -> None:
    report = static_check({"m.c": "int main() { return 0;\n"})
    assert error_count(report) == 1


def test_static_check_ignores_brackets_in_strings_and_comments() -> None:
    src = 'int main() { char *s = "no ) match"; /* ] */ return 0; }\n'
    assert static_check({"m.c": src}) == {}


def test_static_check_flags_empty_file() -> None:
    report = static_check({"empty.py": "   \n"})
    assert "file is empty" in report["empty.py"]["errors"]


def test_static_check_warns_on_placeholder_but_no_error() -> None:
    report = static_check({"a.py": "x = 1  # TODO finish this\n"})
    assert error_count(report) == 0
    assert report["a.py"]["warnings"]


def test_check_text_reports_pass_and_failures() -> None:
    assert check_text({}) == "all automated checks passed"
    text = check_text({"a.py": {"errors": ["boom"], "warnings": ["meh"]}})
    assert "ERROR boom" in text and "warning meh" in text


# ---------------------------------------------------------------- FakeLLM

def test_fake_llm_routes_by_role(budget: Budget) -> None:
    llm = FakeLLM()
    ans = llm.complete(budget, "m", "ROLE: answerer\n...", "q", 100)
    assert isinstance(ans, Reply) and "16" in ans.text
    gen = llm.complete(budget, "m", "ROLE: generator\n...", "p", 100)
    assert "=== FILE:" in gen.text


def test_fake_llm_grade_sequence_escalates(budget: Budget) -> None:
    """The fake grader returns a low score for the first candidate and a high
    one for the third, which is what drives the generate loop in other tests."""
    llm = FakeLLM(grade_sequence=(30, 95), jitter=(0,))
    # candidate 1
    llm.complete(budget, "m", "ROLE: generator\n", "p", 100)
    g1 = extract_json(llm.complete(budget, "m", "ROLE: grader\n", "p", 100).text, {})
    # candidate 2
    llm.complete(budget, "m", "ROLE: generator\n", "p", 100)
    g2 = extract_json(llm.complete(budget, "m", "ROLE: grader\n", "p", 100).text, {})
    s1 = g1["scores"][0]["score"]
    s2 = g2["scores"][0]["score"]
    assert s2 > s1
