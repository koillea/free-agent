"""
generate.py - stage 2: implement the design as candidates, score each against the fixed
rubric, keep it only if it beats its predecessor, otherwise trash it and redesign.

stop when:  best score >= target                      (up to standard)
early stop: `patience` trashed candidates in a row     (no progress, saves tokens/time)
            token or runtime budget hit                (keeps a reserve for finalize)
            max_candidates reached

score = majority-vote rubric score (0-100)
        - 5 per failing verify command / syntax error (free, real checks), max -40

majority vote: the grader scores each candidate `grader_votes` times, each with a
different framing, rubric order and temperature. each criterion gets the median
vote, so one harsh or lenient call can't swing the result. if the first two votes
already agree (within `vote_agree` points) the remaining votes are skipped.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .core import (LLM, Budget, Config, Emit, check_text, error_count, extract_json,
                   noop_emit, parse_files, render_files, static_check)
from .research import Design
from .tools import run_verify, verify_text

GEN_SYS = """ROLE: generator
Implement the DESIGN below. Output ONLY files, each in exactly this format:
=== FILE: relative/path.ext ===
<full file content>
=== END ===
No text outside file blocks. Make the verify commands pass.
When given a CURRENT BEST, output ONLY the files you change; unchanged files are kept.
Use research notes for understanding; never copy sources verbatim.
No placeholders or TODOs: every file must be complete and working."""

# each vote reads the candidate from a different angle so the votes are independent
FRAMINGS = [
    "Grade as a strict senior reviewer deciding whether this ships.",
    "Grade as a tester hunting for the inputs and cases that break it.",
    "Grade as the person who asked for it, checking every requirement was met.",
    "Grade as an expert in the field checking technical accuracy.",
    "Grade as a maintainer who must understand and extend this next month.",
]

GRADE_SYS = """ROLE: grader
Score the candidate strictly against each rubric criterion from 0 to 10.
Be skeptical: failing checks, bugs, unmet requirements, unsupported claims and
placeholders lose points. A 10 means nothing to improve.
Reply ONLY JSON: {"scores": [{"criterion": "...", "score": 0, "issue": "..."}],
"top_issues": ["most important fixes, max 5"]}"""

REDESIGN_SYS = """ROLE: redesigner
The last candidate did NOT beat the best one, so the approach must change.
Revise the implementation steps to avoid the failure. The rubric stays fixed.
Reply ONLY JSON: {"steps": ["..."], "change_summary": "one sentence"}"""


@dataclass
class Candidate:
    n: int
    files: dict
    score: float = 0.0
    rubric_scores: list = field(default_factory=list)
    votes: list = field(default_factory=list)       # total score from each grader vote
    vote_spread: float = 0.0                        # max - min of the votes (disagreement)
    issues: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    verify: list = field(default_factory=list)
    kept: bool = False


@dataclass
class GenResult:
    best: Candidate | None
    history: list
    stop_reason: str
    design: Design


def _candidate_prompt(design: Design, best: Candidate | None, cfg: Config) -> str:
    p = f"TASK:\n{design.task}\n"
    if best:
        p += (f"\nCURRENT BEST (score {best.score:.0f}/100):\n"
              f"{render_files(best.files, cfg.max_render_chars)}\n"
              f"\nFIX THESE ISSUES:\n" + "\n".join(f"- {x}" for x in best.issues[:8]))
    return p


def generate_candidate(n: int, design: Design, best: Candidate | None, llm: LLM,
                       cfg: Config, budget: Budget) -> Candidate:
    # design goes in the system prompt: stable across candidates -> local kv-cache reuse
    system = (f"{GEN_SYS}\n\n{design.profile.block('rules', 'style', 'units')}\n\n"
              f"DESIGN:\n{design.plan_text()}")
    r = llm.complete(budget, cfg.worker_model, system, _candidate_prompt(design, best, cfg),
                     cfg.max_out_tokens, stage=f"generate#{n}")
    files = parse_files(r.text)
    if best:
        files = {**best.files, **files}  # patch: only changed files come back
    return Candidate(n, files)


def _grade_once(i: int, c: Candidate, design: Design, auto: str, files_text: str,
                llm: LLM, cfg: Config, budget: Budget) -> dict:
    """one independent vote: returns {criterion: (score, issue)}, top_issues, total."""
    k = i % len(design.rubric) if design.rubric else 0
    rubric = design.rubric[k:] + design.rubric[:k]  # rotate order: no position bias
    rubric_text = "\n".join(f"- {r['criterion']}: {r.get('how_to_check', '')}" for r in rubric)
    system = (f"{GRADE_SYS}\n{FRAMINGS[i % len(FRAMINGS)]}\n\n"
              f"{design.profile.block('rules', 'units')}\n\nRUBRIC:\n{rubric_text}")
    prompt = f"TASK:\n{design.task}\n\n{auto}\n\nCANDIDATE:\n{files_text}"
    g = extract_json(llm.complete(budget, cfg.grader_model, system, prompt, 800, json_mode=True,
                                  stage=f"grade#{c.n}.{i + 1}",
                                  temperature=min(0.2 + 0.15 * i, 0.8)).text, {})

    by_name = {str(s.get("criterion", "")).strip().lower(): s
               for s in g.get("scores", []) if isinstance(s, dict)}
    scores, total = {}, 0.0
    for r in design.rubric:
        s = by_name.get(r["criterion"].lower(), {})
        try:
            val = max(0.0, min(10.0, float(s.get("score", 0))))
        except (TypeError, ValueError):
            val = 0.0
        scores[r["criterion"]] = (val, str(s.get("issue", "") or ""))
        total += r["weight"] * val / 10
    return {"scores": scores, "top_issues": [str(x) for x in g.get("top_issues", []) or []],
            "total": total}


def score_candidate(c: Candidate, design: Design, llm: LLM, cfg: Config, budget: Budget) -> Candidate:
    if not c.files:
        c.score, c.issues = 0.0, ["no files were produced in the required format"]
        return c

    # free checks first: syntax + real tool runs
    c.checks = static_check(c.files)
    c.verify = run_verify(c.files, design.verify, design.tool_env)
    fails = error_count(c.checks) + sum(1 for v in c.verify if not v["ok"] and not v.get("missing"))
    auto = f"STATIC CHECKS:\n{check_text(c.checks)}\n\nVERIFY RUNS:\n{verify_text(c.verify)}"
    files_text = render_files(c.files, cfg.max_render_chars)

    # majority vote
    votes = []
    for i in range(max(1, cfg.grader_votes)):
        votes.append(_grade_once(i, c, design, auto, files_text, llm, cfg, budget))
        if i == 1 and abs(votes[0]["total"] - votes[1]["total"]) <= cfg.vote_agree:
            break  # two agreeing votes are already a majority: save the rest
        if budget.exhausted(cfg.finalize_reserve):
            break

    rows, total = [], 0.0
    for r in design.rubric:
        vals = [v["scores"][r["criterion"]][0] for v in votes]
        med = statistics.median(vals)
        # take the issue text from the vote closest to the median
        closest = min(votes, key=lambda v: abs(v["scores"][r["criterion"]][0] - med))
        rows.append({"criterion": r["criterion"], "weight": r["weight"], "score": med,
                     "votes": vals, "issue": closest["scores"][r["criterion"]][1]})
        total += r["weight"] * med / 10

    c.votes = [round(v["total"], 1) for v in votes]
    c.vote_spread = round(max(c.votes) - min(c.votes), 1)
    c.rubric_scores = rows
    c.score = round(max(0.0, total - min(40, 5 * fails)), 1)

    # issues: real check failures first, then issues raised by more than one vote's median view
    auto_issues = [f"{p}: {e}" for p, r in c.checks.items() for e in r["errors"]]
    auto_issues += [f"verify failed: {v['cmd']}: {v['out'][-200:]}" for v in c.verify if not v["ok"]]
    median_vote = sorted(votes, key=lambda v: v["total"])[len(votes) // 2]
    crit_issues = [f"{r['criterion']}: {r['issue']}" for r in rows if r["score"] < 9 and r["issue"]]
    c.issues = list(dict.fromkeys(auto_issues + crit_issues + median_vote["top_issues"]))[:8]
    return c


def redesign(design: Design, best: Candidate, trashed: Candidate, llm: LLM,
             cfg: Config, budget: Budget) -> Design:
    prompt = (f"TASK:\n{design.task}\n\nCURRENT STEPS:\n"
              + "\n".join(f"{i}. {s}" for i, s in enumerate(design.steps, 1))
              + f"\n\nBEST SCORE: {best.score}\nTRASHED SCORE: {trashed.score}\n"
              + "TRASHED CANDIDATE ISSUES:\n" + "\n".join(f"- {x}" for x in trashed.issues))
    d = extract_json(llm.complete(budget, cfg.design_model, REDESIGN_SYS, prompt, 800,
                                  json_mode=True, stage="redesign").text, {})
    if d.get("steps"):
        design.steps = [str(s) for s in d["steps"]]
        design.revisions.append(d.get("change_summary", "steps revised"))
    return design


def run_generate(design: Design, llm: LLM, cfg: Config, budget: Budget,
                 emit: Emit = noop_emit) -> GenResult:
    best: Candidate | None = None
    history: list[Candidate] = []
    trashed_streak = 0
    stop = "max candidates reached"

    for n in range(1, cfg.max_candidates + 1):
        if budget.exhausted(cfg.finalize_reserve):
            stop = "early stop: token/runtime budget"
            break

        cand = generate_candidate(n, design, best, llm, cfg, budget)
        cand = score_candidate(cand, design, llm, cfg, budget)
        history.append(cand)

        if best is None or cand.score >= best.score + cfg.min_gain:
            prev = best.score if best else 0
            cand.kept = True
            best = cand
            trashed_streak = 0
            emit("generate", f"candidate {n}: {cand.score:.0f}/100 kept (prev {prev:.0f}), "
                             f"votes {cand.votes}")
            if best.score >= cfg.target_score:
                stop = "target score reached"
                break
        else:
            trashed_streak += 1
            emit("generate", f"candidate {n}: {cand.score:.0f}/100 trashed "
                             f"(best {best.score:.0f}), votes {cand.votes}, redesigning")
            if trashed_streak >= cfg.patience:
                stop = (f"early stop: {trashed_streak} candidate{'s' if trashed_streak > 1 else ''} "
                        "trashed without improvement")
                break
            design = redesign(design, best, cand, llm, cfg, budget)

    return GenResult(best, history, stop, design)
