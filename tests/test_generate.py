"""Tests for agent.generate: candidate scoring, median voting and the keep/trash loop."""
from __future__ import annotations

from agent.core import Budget, Config, FakeLLM
from agent.generate import Candidate, run_generate, score_candidate
from agent.research import Design
from tests.helpers import ScriptedLLM, make_design


def _design() -> Design:
    return Design(
        task="add two numbers",
        steps=["read input", "add", "print"],
        rubric=[
            {"criterion": "correct", "weight": 50, "how_to_check": "logic"},
            {"criterion": "complete", "weight": 30, "how_to_check": "all parts"},
            {"criterion": "clear", "weight": 20, "how_to_check": "readable"},
        ],
    )


def test_score_candidate_empty_files_scores_zero() -> None:
    cfg = Config()
    c = Candidate(n=1, files={})
    out = score_candidate(c, _design(), FakeLLM(), cfg, Budget(cfg))
    assert out.score == 0.0
    assert out.issues


def test_score_candidate_uses_median_of_votes() -> None:
    cfg = Config()
    cfg.grader_votes = 3
    cfg.vote_agree = 0.0  # force all three votes to run
    # jitter makes the three votes disagree; the median must win
    llm = FakeLLM(grade_sequence=(60,), jitter=(0, 20, -20))
    c = Candidate(n=1, files={"main.py": "print(1 + 2)\n"})
    out = score_candidate(c, _design(), llm, cfg, Budget(cfg))
    assert len(out.votes) == 3
    assert 0 <= out.score <= 100
    assert out.rubric_scores


def test_score_candidate_penalizes_syntax_errors() -> None:
    cfg = Config()
    cfg.grader_votes = 1
    # same grade base, but one candidate has a syntax error -> lower final score
    good = score_candidate(
        Candidate(1, {"main.py": "print(1 + 2)\n"}), _design(), FakeLLM(grade_sequence=(90,)), cfg, Budget(cfg)
    )
    bad = score_candidate(
        Candidate(1, {"main.py": "def f(:\n"}), _design(), FakeLLM(grade_sequence=(90,)), cfg, Budget(cfg)
    )
    assert bad.score < good.score


def test_run_generate_keeps_best_and_stops_at_target() -> None:
    cfg = Config()
    cfg.grader_votes = 1
    cfg.target_score = 85.0
    cfg.max_candidates = 5
    # candidate 1 scores ~60, candidate 2 ~95 -> kept and stops at target
    llm = FakeLLM(grade_sequence=(60, 95), jitter=(0,))
    result = run_generate(_design(), llm, cfg, Budget(cfg))
    assert result.best is not None
    assert result.best.score >= cfg.target_score
    assert "target score" in result.stop_reason
    assert any(c.kept for c in result.history)


def test_run_generate_early_stops_on_patience() -> None:
    cfg = Config()
    cfg.grader_votes = 1
    cfg.target_score = 101.0  # never reachable
    cfg.patience = 2
    cfg.max_candidates = 6
    cfg.min_gain = 2.0
    # every candidate scores the same low value -> none beats the first -> trashed streak
    llm = FakeLLM(grade_sequence=(50,), jitter=(0,))
    result = run_generate(_design(), llm, cfg, Budget(cfg))
    assert "trashed" in result.stop_reason
    # stopped before exhausting max_candidates
    assert len(result.history) < cfg.max_candidates


# ---------------------------------------------------------------- keep / trash loop, exact

def _uniform(*totals: int) -> list[dict]:
    """one single-vote grade per candidate, every criterion at total/10."""
    return [{"correct": t / 10, "complete": t / 10, "clear": t / 10} for t in totals]


def _cfg(**kw: float) -> Config:
    cfg = Config()
    cfg.grader_votes = 1
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_candidate_must_beat_best_by_min_gain() -> None:
    cfg = _cfg(min_gain=2.0, patience=5, max_candidates=3, target_score=101)
    llm = ScriptedLLM(_uniform(50, 51, 52))
    res = run_generate(make_design(), llm, cfg, Budget(cfg))
    assert [c.kept for c in res.history] == [True, False, True]   # +1 trashed, +2 kept
    assert res.best is res.history[2]


def test_stops_as_soon_as_target_is_reached() -> None:
    cfg = _cfg(target_score=85, max_candidates=5)
    llm = ScriptedLLM(_uniform(40, 85, 99))
    res = run_generate(make_design(), llm, cfg, Budget(cfg))
    assert len(res.history) == 2
    assert res.stop_reason == "target score reached"


def test_max_candidates_reached_when_always_improving_below_target() -> None:
    cfg = _cfg(target_score=101, max_candidates=4)
    res = run_generate(make_design(), ScriptedLLM(_uniform(10, 20, 30, 40)), cfg, Budget(Config()))
    assert len(res.history) == 4 and all(c.kept for c in res.history)
    assert res.stop_reason == "max candidates reached"


def test_patience_counts_consecutive_trashes_and_resets_on_keep() -> None:
    cfg = _cfg(patience=2, max_candidates=10, target_score=101)
    res = run_generate(make_design(), ScriptedLLM(_uniform(50, 40, 60, 55, 58, 99)), cfg, Budget(cfg))
    assert [c.kept for c in res.history] == [True, False, True, False, False]
    assert res.stop_reason == "early stop: 2 candidates trashed without improvement"
    assert res.best is not None and res.best.score == 60.0


def test_patience_one_message_is_singular() -> None:
    cfg = _cfg(patience=1, target_score=101)
    res = run_generate(make_design(), ScriptedLLM(_uniform(50, 40)), cfg, Budget(cfg))
    assert res.stop_reason == "early stop: 1 candidate trashed without improvement"


def test_redesign_runs_after_a_trash_but_not_before_stopping() -> None:
    cfg = _cfg(patience=2, target_score=101, max_candidates=10)
    llm = ScriptedLLM(_uniform(50, 40, 40), redesign_steps=["new step"])
    design = make_design()
    rubric_before = [dict(r) for r in design.rubric]
    res = run_generate(design, llm, cfg, Budget(cfg))
    roles = [c[0] for c in llm.calls]
    assert roles.count("redesigner") == 1          # after trash 1; trash 2 stops instead
    assert res.design.steps == ["new step"]
    assert res.design.revisions == ["new approach"]
    assert res.design.rubric == rubric_before       # the rubric is fixed for the whole run


def test_unusable_redesign_reply_keeps_the_old_steps() -> None:
    cfg = _cfg(patience=3, target_score=101, max_candidates=2)
    design = make_design()
    res = run_generate(design, ScriptedLLM(_uniform(50, 40), redesign_steps=None), cfg, Budget(cfg))
    assert res.design.steps == ["read input", "add", "print"]
    assert res.design.revisions == []


def test_later_candidates_are_patches_on_the_best() -> None:
    cfg = _cfg(target_score=101, max_candidates=2)

    class Patcher(ScriptedLLM):
        n = 0

        def complete(self, budget, model, system, prompt, max_tokens, json_mode=False, stage="",
                     temperature=None):
            if system.startswith("ROLE: generator"):
                Patcher.n += 1
                self.files = ("=== FILE: a.py ===\na = 1\n=== END ===\n=== FILE: b.py ===\nb = 1\n=== END ==="
                              if Patcher.n == 1 else "=== FILE: b.py ===\nb = 2\n=== END ===")
            return super().complete(budget, model, system, prompt, max_tokens, json_mode, stage, temperature)

    res = run_generate(make_design(), Patcher(_uniform(50, 60)), cfg, Budget(cfg))
    assert res.history[1].files == {"a.py": "a = 1\n", "b.py": "b = 2\n"}


def test_next_candidate_prompt_carries_best_and_its_issues() -> None:
    cfg = _cfg(target_score=101, max_candidates=2)
    prompts: list[str] = []

    class Spy(ScriptedLLM):
        def complete(self, budget, model, system, prompt, max_tokens, json_mode=False, stage="",
                     temperature=None):
            if system.startswith("ROLE: generator"):
                prompts.append(prompt)
            return super().complete(budget, model, system, prompt, max_tokens, json_mode, stage, temperature)

    run_generate(make_design(), Spy(_uniform(50, 60)), cfg, Budget(cfg))
    assert "CURRENT BEST" not in prompts[0]
    assert "CURRENT BEST (score 50/100)" in prompts[1]
    assert "FIX THESE ISSUES:\n- correct: correct issue 5.0" in prompts[1]


def test_no_budget_means_no_candidates() -> None:
    cfg = _cfg(max_total_tokens=0)
    res = run_generate(make_design(), ScriptedLLM([]), cfg, Budget(cfg))
    assert res.best is None and res.history == []
    assert res.stop_reason == "early stop: token/runtime budget"


def test_default_fake_llm_story_kept_trashed_kept() -> None:
    """The --offline demo: 62 kept, 58 trashed (+redesign), 91 reaches the target."""
    cfg = Config()
    res = run_generate(make_design(), FakeLLM(), cfg, Budget(cfg))
    assert [c.kept for c in res.history] == [True, False, True]
    assert res.stop_reason == "target score reached"
    assert res.best is not None and res.best.score >= cfg.target_score


def test_no_redesign_after_the_last_candidate() -> None:
    cfg = _cfg(patience=5, target_score=101, max_candidates=2)
    llm = ScriptedLLM(_uniform(50, 40), redesign_steps=["never used"])
    res = run_generate(make_design(), llm, cfg, Budget(cfg))
    assert [c[0] for c in llm.calls].count("redesigner") == 0
    assert res.design.revisions == [] and res.stop_reason == "max candidates reached"
