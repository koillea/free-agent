"""
generate.py - stage 2: implement the design as candidates, score each against the fixed
rubric, keep it only if it beats its predecessor, otherwise trash it and redesign.

stop when:  best score >= target                      (up to standard)
early stop: `patience` trashed candidates in a row     (no progress, saves tokens/time)
            token or runtime budget hit                (keeps a reserve for finalize)
            max_candidates reached

score = rubric score from the grader (0-100)
        - 5 per failing verify command / syntax error (free, real checks), max -40
"""

from __future__ import annotations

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
    system = f"{GEN_SYS}\n\nDESIGN:\n{design.plan_text()}"
    r = llm.complete(budget, cfg.worker_model, system, _candidate_prompt(design, best, cfg),
                     cfg.max_out_tokens, stage=f"generate#{n}")
    files = parse_files(r.text)
    if best:
        files = {**best.files, **files}  # patch: only changed files come back
    return Candidate(n, files)


def score_candidate(c: Candidate, design: Design, llm: LLM, cfg: Config, budget: Budget) -> Candidate:
    if not c.files:
        c.score, c.issues = 0.0, ["no files were produced in the required format"]
        return c

    # free checks first: syntax + real tool runs
    c.checks = static_check(c.files)
    c.verify = run_verify(c.files, design.verify, design.tool_env)
    fails = error_count(c.checks) + sum(1 for v in c.verify if not v["ok"] and not v.get("missing"))

    auto = f"STATIC CHECKS:\n{check_text(c.checks)}\n\nVERIFY RUNS:\n{verify_text(c.verify)}"
    system = f"{GRADE_SYS}\n\nRUBRIC:\n{design.rubric_text()}"
    prompt = (f"TASK:\n{design.task}\n\n{auto}\n\nCANDIDATE:\n"
              f"{render_files(c.files, cfg.max_render_chars)}")
    g = extract_json(llm.complete(budget, cfg.grader_model, system, prompt, 800,
                                  json_mode=True, stage=f"grade#{c.n}").text, {})

    by_name = {str(s.get("criterion", "")).lower(): s for s in g.get("scores", []) if isinstance(s, dict)}
    total, rows = 0.0, []
    for r in design.rubric:
        s = by_name.get(r["criterion"].lower(), {})
        try:
            val = max(0, min(10, float(s.get("score", 0))))
        except (TypeError, ValueError):
            val = 0
        total += r["weight"] * val / 10
        rows.append({"criterion": r["criterion"], "weight": r["weight"],
                     "score": val, "issue": s.get("issue", "")})

    c.rubric_scores = rows
    c.score = round(max(0.0, total - min(40, 5 * fails)), 1)
    auto_issues = [f"{p}: {e}" for p, r in c.checks.items() for e in r["errors"]]
    auto_issues += [f"verify failed: {v['cmd']}: {v['out'][-200:]}" for v in c.verify if not v["ok"]]
    c.issues = (auto_issues + [str(x) for x in g.get("top_issues", [])])[:8]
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
            emit("generate", f"candidate {n}: {cand.score:.0f}/100 kept (prev {prev:.0f})")
            if best.score >= cfg.target_score:
                stop = "target score reached"
                break
        else:
            trashed_streak += 1
            emit("generate", f"candidate {n}: {cand.score:.0f}/100 trashed "
                             f"(best {best.score:.0f}), redesigning")
            if trashed_streak >= cfg.patience:
                stop = f"early stop: {trashed_streak} candidates trashed without improvement"
                break
            design = redesign(design, best, cand, llm, cfg, budget)

    return GenResult(best, history, stop, design)
