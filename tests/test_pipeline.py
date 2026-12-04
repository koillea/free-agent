"""End-to-end through agent.Agent and the CLI, offline: FakeLLM for the model,
FakeInstaller/FakeSearcher for the other two seams. Covers mode routing, the three
stages wired together, output packaging, and failure reporting."""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from agent import Agent, AgentResult, Config, FakeLLM
from agent.__main__ import main
from tests.helpers import FakeInstaller, FakeSearcher


def _agent(cfg: Config | None = None, **kw: object) -> tuple[Agent, FakeInstaller, list[tuple[str, str]]]:
    cfg = cfg or Config()
    cfg.web_results = 0
    inst = FakeInstaller()
    agent = Agent(FakeLLM(), cfg, installer=inst, **kw)  # type: ignore[arg-type]
    return agent, inst, []


def _run(task: str, tmp_path: Path, **kw: object) -> tuple[AgentResult, list[tuple[str, str]]]:
    agent, _, events = _agent()
    res = agent.run(task, out_dir=str(tmp_path), on_event=lambda s, m: events.append((s, m)), **kw)  # type: ignore[arg-type]
    return res, events


def test_answer_mode_makes_one_call_and_no_files(tmp_path: Path) -> None:
    res, events = _run("what is 20% of 80?", tmp_path)
    assert res.ok and res.mode == "answer"
    assert res.message == "20% of 80 is 16."
    assert res.package_path == "" and res.files == []
    assert res.usage["calls"] == 1
    assert list(tmp_path.iterdir()) == []


def test_quick_mode_writes_one_markdown_file(tmp_path: Path) -> None:
    res, events = _run("write a packing list for a camping trip", tmp_path)
    assert res.mode == "quick" and res.ok
    assert res.package_path.endswith(".md")
    text = Path(res.package_path).read_text()
    assert "# Report" in text and "## main.py" in text
    assert "print('hello world')" in text          # reviewer edit applied
    mode_line = next(m for s, m in events if s == "mode")
    assert "grader_votes: 3 -> 1" in mode_line


def test_full_mode_zip_contains_files_and_report(tmp_path: Path) -> None:
    res, events = _run("write a packing list", tmp_path, mode="full")
    assert res.mode == "full" and res.domain == "general"
    assert res.stop_reason == "target score reached"
    assert res.score >= 85
    with zipfile.ZipFile(res.package_path) as z:
        names = sorted(n.split("/", 1)[1] for n in z.namelist())
        report = z.read(next(n for n in z.namelist() if n.endswith("REPORT.md"))).decode()
    assert names == ["NOTES.md", "REPORT.md", "main.py"]
    assert "## Candidates" in report and "trashed" in report and "kept" in report
    stages = [m for s, m in events if s == "stage"]
    assert stages == ["1/3 research + design", "2/3 generate", "3/3 finalize"]


def test_engineering_task_routes_to_full_with_its_domain(tmp_path: Path) -> None:
    res, _ = _run("write a verilog alu with a testbench", tmp_path)
    assert res.mode == "full" and res.domain.startswith("digital-hardware")
    assert res.package_path.endswith(".zip")


def test_forced_mode_and_format(tmp_path: Path) -> None:
    res, _ = _run("what is 20% of 80?", tmp_path, mode="full", output_format="folder")
    assert res.mode == "full"
    assert (Path(res.package_path) / "REPORT.md").exists()


def test_domain_profile_config_applies_to_that_run_only(tmp_path: Path) -> None:
    agent, _, _ = _agent()
    events: list[tuple[str, str]] = []
    agent.run("x", out_dir=str(tmp_path), domain="civil-structural", mode="full",
              on_event=lambda s, m: events.append((s, m)))
    assert "target_score: 85.0 -> 90" in dict(events)["domain"]
    assert agent.cfg.target_score == 85.0 and agent.cfg.grader_votes == 3


def test_quick_mode_does_not_leak_into_the_next_run(tmp_path: Path) -> None:
    agent, _, _ = _agent()
    agent.run("draft a cover letter", out_dir=str(tmp_path))
    assert agent.cfg.grader_votes == 3 and agent.cfg.max_candidates == 5


def test_errors_come_back_as_a_result_not_an_exception(tmp_path: Path) -> None:
    res, events = _run("x", tmp_path, domain="no-such-domain")
    assert not res.ok
    assert "unknown domain" in res.error
    assert res.message.startswith("**Agent failed:**")
    assert events[-1][0] == "error"


def test_installer_seam_receives_the_plans_tools(tmp_path: Path) -> None:
    agent, inst, _ = _agent()
    agent.run("write a packing list", out_dir=str(tmp_path))
    assert inst.requests == [[]]        # fake designer asks for no tools; web is off


def test_searcher_seam_is_used_when_web_is_on(tmp_path: Path) -> None:
    cfg = Config()
    searcher = FakeSearcher([{"title": "Adders", "url": "https://ex.org/adder", "snippet": "carry chain"}],
                            pages={"https://ex.org/adder": "ripple carry adder notes " * 20})
    inst = FakeInstaller()
    agent = Agent(FakeLLM(), cfg, searcher=searcher, installer=inst)
    res = agent.run("compare the latest adders", out_dir=str(tmp_path), mode="full")
    assert res.ok
    assert searcher.queries                                   # queries were sent
    assert inst.requests[0] == ["pip:fake-search-lib"]        # searcher.requires installed first
    with zipfile.ZipFile(res.package_path) as z:
        report = z.read(next(n for n in z.namelist() if n.endswith("REPORT.md"))).decode()
    assert "## Sources\n1. [Adders](https://ex.org/adder)" in report


def test_result_is_json_serializable(tmp_path: Path) -> None:
    res, _ = _run("draft a cover letter", tmp_path)
    assert json.loads(json.dumps(res.to_dict()))["mode"] == "quick"


# ---------------------------------------------------------------- cli

def test_cli_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["write a verilog alu", "--offline", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "[mode] full" in out and "**Done** - score" in out
    assert list(tmp_path.glob("*.zip"))


def test_cli_list_domains(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--list-domains"])
    out = capsys.readouterr().out
    assert "digital-hardware" in out and "general" in out


def test_cli_requires_a_task() -> None:
    with pytest.raises(SystemExit):
        main([])


def test_cli_model_flags_set_every_stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Config] = {}

    def fake_run(self: Agent, *a: object, **k: object) -> AgentResult:
        seen["cfg"] = self.cfg
        return AgentResult(True, message="ok")

    monkeypatch.setattr(Agent, "run", fake_run)
    main(["t", "--offline", "--model", "big", "--small-model", "small", "--votes", "5"])
    c = seen["cfg"]
    assert (c.design_model, c.worker_model) == ("big", "big")
    assert (c.research_model, c.grader_model, c.review_model) == ("small", "small", "small")
    assert c.grader_votes == 5 and c.web_results == 0


def test_python_dash_m_entry_point(tmp_path: Path) -> None:
    r = subprocess.run([sys.executable, "-m", "agent", "what is 20% of 80?", "--offline",
                        "--out", str(tmp_path)], capture_output=True, text=True, timeout=60,
                       cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr
    assert "20% of 80 is 16." in r.stdout
