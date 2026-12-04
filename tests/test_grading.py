"""Grading math in agent.generate.score_candidate: per-criterion median of votes,
the early skip when two votes agree, the check penalty, and robustness to bad grader
output. Uses ScriptedLLM so every vote is exact."""
from __future__ import annotations

import pytest

from agent.core import Budget, Config
from agent.generate import FRAMINGS, Candidate, score_candidate
from tests.helpers import ScriptedLLM, make_design

GOOD = {"main.py": "print(1 + 2)\n"}


def _score(votes: list[dict], cfg: Config | None = None, files: dict | None = None, design=None):
    cfg = cfg or Config()
    llm = ScriptedLLM(votes)
    c = score_candidate(Candidate(1, dict(files or GOOD)), design or make_design(), llm, cfg, Budget(cfg))
    return c, llm


def test_median_is_taken_per_criterion_not_per_total() -> None:
    # totals 60, 80, 76 -> the median *total* would be 76, but each criterion takes its own
    # median: correct 8, complete 6, clear 7 -> 0.5*80 + 0.3*60 + 0.2*70 = 72
    c, llm = _score([{"correct": 6, "complete": 6, "clear": 6},
                     {"correct": 8, "complete": 8, "clear": 8},
                     {"correct": 10, "complete": 4, "clear": 7}])
    assert len(llm.grader_calls()) == 3
    assert c.votes == [60.0, 80.0, 76.0]
    assert c.vote_spread == 20.0
    assert [r["score"] for r in c.rubric_scores] == [8, 6, 7]
    assert [r["votes"] for r in c.rubric_scores] == [[6, 8, 10], [6, 8, 4], [6, 8, 7]]
    assert c.score == 72.0


def test_one_outlier_vote_cannot_move_the_median() -> None:
    harsh = {"correct": 0, "complete": 0, "clear": 0}
    c, _ = _score([{"correct": 9, "complete": 9, "clear": 9}, harsh, {"correct": 9, "complete": 9, "clear": 9}],
                  cfg=_cfg(vote_agree=-1))
    assert c.score == 90.0


def test_issue_text_comes_from_vote_closest_to_median() -> None:
    c, _ = _score([{"correct": 2, "complete": 9, "clear": 9},
                   {"correct": 7, "complete": 9, "clear": 9},
                   {"correct": 10, "complete": 9, "clear": 9}], cfg=_cfg(vote_agree=-1))
    assert c.rubric_scores[0]["issue"] == "correct issue 7"


def _cfg(**kw: float) -> Config:
    cfg = Config()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_two_agreeing_votes_skip_the_third() -> None:
    # totals 60 and 62 are within vote_agree=5: with two votes the median is their mean
    c, llm = _score([{"correct": 6, "complete": 6, "clear": 6},
                     {"correct": 6, "complete": 6, "clear": 7}])
    assert len(llm.grader_calls()) == 2
    assert c.votes == [60.0, 62.0]
    assert c.score == 61.0


def test_agreement_threshold_is_inclusive() -> None:
    _, llm = _score([{"correct": 6, "complete": 6, "clear": 6},
                     {"correct": 7, "complete": 6, "clear": 6}])   # 60 vs 65: exactly 5 apart
    assert len(llm.grader_calls()) == 2


def test_more_votes_run_when_first_two_disagree() -> None:
    votes = [{"correct": s, "complete": s, "clear": s} for s in (2, 9, 5, 5, 5)]
    _, llm = _score(votes, cfg=_cfg(grader_votes=5))
    assert len(llm.grader_calls()) == 5


@pytest.mark.parametrize("n,expected", [(1, 1), (0, 1), (-3, 1)])
def test_at_least_one_vote_always_runs(n: int, expected: int) -> None:
    votes = [{"correct": 5, "complete": 5, "clear": 5}] * 3
    _, llm = _score(votes, cfg=_cfg(grader_votes=n))
    assert len(llm.grader_calls()) == expected


def test_low_budget_stops_voting_early() -> None:
    cfg = _cfg(max_total_tokens=20)   # one scripted call = 20 tokens -> over the 85% line
    votes = [{"correct": 1, "complete": 1, "clear": 1}, {"correct": 9, "complete": 9, "clear": 9}]
    c, llm = _score(votes, cfg=cfg)
    assert len(llm.grader_calls()) == 1
    assert c.score == 10.0


def test_votes_are_independent_framings_temperatures_and_rubric_order() -> None:
    votes = [{"correct": s, "complete": s, "clear": s} for s in (2, 9, 5)]
    _, llm = _score(votes)
    calls = llm.grader_calls()
    assert [round(t or 0, 2) for _, _, t, _ in calls] == [0.2, 0.35, 0.5]
    for i, (_, stage, _, system) in enumerate(calls):
        assert FRAMINGS[i] in system
        assert stage == f"grade#1.{i + 1}"
    first_criterion = [s.split("RUBRIC:\n", 1)[1].split(":", 1)[0] for *_, s in calls]
    assert first_criterion == ["- correct", "- complete", "- clear"]


# ---------------------------------------------------------------- penalties

def test_each_syntax_error_costs_five_points() -> None:
    perfect = {"correct": 10, "complete": 10, "clear": 10}
    files = {**GOOD, "bad.py": "def f(:\n"}
    c, _ = _score([perfect, perfect], files=files)
    assert c.score == 95.0
    assert c.issues[0].startswith("bad.py: python syntax error")


def test_penalty_is_capped_at_forty() -> None:
    perfect = {"correct": 10, "complete": 10, "clear": 10}
    files = {f"bad{i}.py": "def f(:\n" for i in range(12)}
    c, _ = _score([perfect, perfect], files=files)
    assert c.score == 60.0


def test_score_never_goes_negative() -> None:
    low = {"correct": 1, "complete": 1, "clear": 1}
    files = {f"bad{i}.py": "def f(:\n" for i in range(12)}
    c, _ = _score([low, low], files=files)
    assert c.score == 0.0


def test_disallowed_verify_program_is_penalized() -> None:
    perfect = {"correct": 10, "complete": 10, "clear": 10}
    design = make_design(verify=["rm -rf ."])
    c, _ = _score([perfect, perfect], design=design)
    assert c.score == 95.0
    assert c.verify[0] == {"cmd": "rm -rf .", "ok": False, "out": "'rm' not allowed"}


def test_allowed_but_missing_program_is_not_penalized() -> None:
    perfect = {"correct": 10, "complete": 10, "clear": 10}
    design = make_design(verify=["no-such-simulator-xyz --run"])
    design.tool_env.allowed.add("no-such-simulator-xyz")   # allowed, but not installed
    c, _ = _score([perfect, perfect], design=design)
    assert c.score == 100.0
    assert c.verify[0]["missing"] is True


def test_failing_verify_command_is_penalized() -> None:
    perfect = {"correct": 10, "complete": 10, "clear": 10}
    design = make_design(verify=["python -c \"raise SystemExit(1)\""])
    c, _ = _score([perfect, perfect], design=design)
    assert c.score == 95.0
    assert any(i.startswith("verify failed") for i in c.issues)


def test_passing_verify_command_costs_nothing() -> None:
    perfect = {"correct": 10, "complete": 10, "clear": 10}
    design = make_design(verify=["python main.py"])
    c, _ = _score([perfect, perfect], design=design)
    assert c.score == 100.0
    assert c.verify[0]["ok"] and c.verify[0]["out"] == "3"


# ---------------------------------------------------------------- bad grader output

@pytest.mark.parametrize("bad", ["NaN", "nan", "inf", "high", None, [], {}])
def test_unparseable_scores_count_as_zero_not_ten(bad: object) -> None:
    v = {"correct": bad, "complete": 10, "clear": 10}
    c, _ = _score([v, v])
    assert c.rubric_scores[0]["score"] == 0.0
    assert c.score == 50.0


def test_scores_are_clamped_to_0_10() -> None:
    v = {"correct": 15, "complete": -3, "clear": "7"}
    c, _ = _score([v, v])
    assert [r["score"] for r in c.rubric_scores] == [10.0, 0.0, 7.0]


def test_criterion_names_match_case_and_space_insensitively() -> None:
    v = {"  CORRECT ": 10, "Complete": 10, "clear": 10}
    c, _ = _score([v, v])
    assert c.score == 100.0


def test_criterion_the_grader_skipped_scores_zero() -> None:
    v = {"correct": 10, "complete": 10}     # "clear" missing
    c, _ = _score([v, v])
    assert c.score == 80.0


def test_grader_reply_without_json_scores_zero() -> None:
    cfg = Config()

    class Garbage(ScriptedLLM):
        def complete(self, budget, model, system, prompt, max_tokens, json_mode=False, stage="",
                     temperature=None):
            from agent.core import Reply
            budget.add(model, {"in": 1, "out": 1}, stage)
            return Reply("I think it's pretty good!")

    c = score_candidate(Candidate(1, dict(GOOD)), make_design(), Garbage(), cfg, Budget(cfg))
    assert c.score == 0.0


def test_empty_candidate_scores_zero_without_calling_grader() -> None:
    cfg = Config()
    llm = ScriptedLLM([])
    out = score_candidate(Candidate(1, {}), make_design(), llm, cfg, Budget(cfg))
    assert out.score == 0.0
    assert out.issues == ["no files were produced in the required format"]
    assert llm.calls == []


def test_issues_order_checks_first_then_criteria_then_top_issues_capped_at_8() -> None:
    v = {"correct": 5, "complete": 5, "clear": 9}
    files = {**GOOD, "bad.py": "def f(:\n"}
    c, _ = _score([v, v], files=files)
    assert c.issues[0].startswith("bad.py:")
    assert c.issues[1] == "correct: correct issue 5"
    assert c.issues[2] == "complete: complete issue 5"
    assert not any(i.startswith("clear:") for i in c.issues)   # 9+ is not an issue
    assert c.issues[-1].startswith("top issue from vote")
    assert len(c.issues) <= 8
