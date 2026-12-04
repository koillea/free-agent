"""Tests for agent.finalize: edit application, packaging and reports."""
from __future__ import annotations

import zipfile

from agent.finalize import _slug, apply_edits, build_report, package
from agent.generate import Candidate, GenResult
from agent.research import Design


def test_apply_edits_applies_unique_find() -> None:
    files = {"a.py": "print('hello wrold')\n"}
    out, applied, skipped = apply_edits(files, [{"path": "a.py", "find": "wrold", "replace": "world"}])
    assert out["a.py"] == "print('hello world')\n"
    assert len(applied) == 1 and not skipped


def test_apply_edits_skips_ambiguous_or_missing() -> None:
    files = {"a.py": "x x\n"}
    out, applied, skipped = apply_edits(
        files,
        [
            {"path": "a.py", "find": "x", "replace": "y"},   # appears twice -> skip
            {"path": "missing.py", "find": "a", "replace": "b"},  # no such file
        ],
    )
    assert out == files
    assert not applied and len(skipped) == 2


def test_apply_edits_ignores_non_dict() -> None:
    files = {"a.py": "1\n"}
    out, applied, skipped = apply_edits(files, ["not a dict", None])
    assert out == files and not applied


def test_slug_is_filesystem_safe() -> None:
    slug = _slug("Write a 4-bit ALU! (in Verilog)")
    assert "/" not in slug and " " not in slug
    assert slug.startswith("write-a-4-bit-alu")


def test_package_zip(tmp_path) -> None:
    path = package({"main.py": "print(1)\n"}, "# Report\n", "zip", str(tmp_path), "demo")
    assert path.endswith(".zip")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    assert any(n.endswith("main.py") for n in names)
    assert any(n.endswith("REPORT.md") for n in names)


def test_package_folder(tmp_path) -> None:
    path = package({"main.py": "print(1)\n"}, "# Report\n", "folder", str(tmp_path), "demo")
    from pathlib import Path

    assert (Path(path) / "main.py").read_text() == "print(1)\n"
    assert (Path(path) / "REPORT.md").exists()


def test_package_md(tmp_path) -> None:
    path = package({"main.py": "print(1)\n"}, "# Report\n", "md", str(tmp_path), "demo")
    text = open(path).read()
    assert "# Report" in text and "main.py" in text and "print(1)" in text


def test_package_unknown_format_falls_back_to_zip(tmp_path) -> None:
    path = package({"a.py": "1\n"}, "r", "docx", str(tmp_path), "demo")
    assert path.endswith(".zip")


def test_build_report_contains_key_sections() -> None:
    design = Design(
        task="add numbers",
        problem="sum two ints",
        steps=["read", "add"],
        rubric=[{"criterion": "correct", "weight": 100, "how_to_check": "x"}],
        sources=[{"n": 1, "url": "https://example.com", "title": "Example"}],
    )
    best = Candidate(n=1, files={"main.py": "print(1)\n"}, score=90.0, kept=True)
    best.rubric_scores = [
        {"criterion": "correct", "weight": 100, "score": 9, "votes": [9], "issue": ""}
    ]
    from agent.core import Budget, Config

    gen = GenResult(best=best, history=[best], stop_reason="target score reached", design=design)
    report = build_report(gen, {"applied": [], "unfixable": []}, {}, [], Budget(Config()))
    assert "# Report" in report
    assert "add numbers" in report
    assert "## Plan" in report
    assert "## Sources" in report
    assert "Example" in report
