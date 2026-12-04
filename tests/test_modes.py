"""Tests for agent.modes: the keyword-based mode router (no LLM call)."""
from __future__ import annotations

import pytest

from agent.core import Config
from agent.domains import DomainProfile
from agent.modes import apply_quick, choose_mode

GENERAL = DomainProfile(name="general")
HARDWARE = DomainProfile(name="digital-hardware")


def mode(task: str, profile: DomainProfile = GENERAL, **kw) -> str:
    return choose_mode(task, profile, **kw)[0]


def test_plain_question_is_answer_mode() -> None:
    assert mode("what is 15% of 80?") == "answer"
    assert mode("how does a hash map work") == "answer"


def test_make_request_is_not_answer() -> None:
    # a question word plus a "make" word is a task, not a plain question
    assert mode("how do I write a cover letter? write one") != "answer"


def test_short_general_task_is_quick() -> None:
    assert mode("write a packing list for a camping trip") == "quick"
    assert mode("draft a cover letter") == "quick"


def test_long_task_is_full() -> None:
    long_task = "write " + "word " * 45
    assert mode(long_task) == "full"


def test_specialized_domain_forces_full() -> None:
    assert mode("write an alu", HARDWARE) == "full"


def test_research_words_force_full() -> None:
    assert mode("compare the latest gpus") == "full"
    assert mode("summarize with sources") == "full"


def test_docs_dir_forces_full() -> None:
    assert mode("do the lab", docs_dir="/tmp/lab") == "full"


def test_forced_mode_wins() -> None:
    assert mode("what is 2+2?", forced="full") == "full"


def test_forced_auto_is_ignored() -> None:
    # "auto" is not a real forced mode; it falls through to detection
    assert mode("what is 2+2?", forced="auto") == "answer"


def test_unknown_forced_mode_raises() -> None:
    with pytest.raises(ValueError):
        choose_mode("x", GENERAL, forced="turbo")


def test_apply_quick_mutates_config_and_reports_changes() -> None:
    cfg = Config()
    changed = apply_quick(cfg)
    assert cfg.web_results == 0
    assert cfg.grader_votes == 1
    assert cfg.max_candidates == 2
    assert cfg.target_score == 80.0
    assert any("grader_votes" in c for c in changed)


def test_apply_quick_is_idempotent() -> None:
    cfg = Config()
    apply_quick(cfg)
    assert apply_quick(cfg) == []
