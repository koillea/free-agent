"""
finalize.py - stage 3: second screening, then package the deliverable.

  1. free checks again: syntax + verify runs
  2. reviewer (small model) hunts bugs, typos, syntax errors, broken references and
     misinformation, and returns small find/replace edits (cheap: no full rewrites)
  3. if real errors remain and budget allows, one targeted fix pass on just those files
  4. package: zip (default), folder, or md; REPORT.md carries findings, scores and sources
"""

from __future__ import annotations

import re
import time
import zipfile
from pathlib import Path
from typing import Any, TypedDict, cast

from .contracts import CheckReport, Edit, VerifyResult
from .core import (
    LLM,
    Budget,
    Config,
    Emit,
    check_text,
    error_count,
    extract_json,
    noop_emit,
    parse_files,
    render_files,
    static_check,
)
from .generate import GEN_SYS, GenResult
from .tools import run_verify, verify_text

REVIEW_SYS = """ROLE: reviewer
Final screening before delivery. Find: bugs, syntax errors, typos, wrong or
unsupported technical claims (check against the research notes), broken references
between files, and requirements from the task that are not met.
Reply ONLY JSON: {"edits": [{"path": "...", "find": "exact text copied from the file",
"replace": "fixed text", "reason": "..."}], "unfixable": ["problems an edit can't fix"]}
Each "find" must appear exactly once in that file and be as short as possible.
Do not restyle or rewrite working code. Empty lists if nothing is wrong."""


class Review(TypedDict):
    applied: list[Edit]
    unfixable: list[str]


def apply_edits(files: dict[str, str], edits: list[Any]) -> tuple[dict[str, str], list[Edit], list[Any]]:
    """apply find/replace edits that are unambiguous: the file exists and `find` occurs
    exactly once. returns (new files, applied, skipped); the input dict is not changed."""
    files = dict(files)
    applied: list[Edit] = []
    skipped: list[Any] = []
    for e in edits:
        if not isinstance(e, dict):
            continue
        p, f, r = e.get("path"), e.get("find"), e.get("replace")
        if p in files and isinstance(f, str) and isinstance(r, str) and f and files[p].count(f) == 1:
            files[p] = files[p].replace(f, r)
            applied.append(cast(Edit, e))
        else:
            skipped.append(e)
    return files, applied, skipped


def _slug(text: str) -> str:
    """filesystem-safe package name: first 40 chars of the task + a timestamp."""
    return (re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "task") + time.strftime("-%Y%m%d-%H%M%S")


def build_report(gen: GenResult, review: Review, final_checks: CheckReport, verify: list[VerifyResult],
                 budget: Budget) -> str:
    """REPORT.md: plan, redesigns, rubric votes, candidate history, tools, final checks,
    review fixes, known issues, research notes and sources."""
    d, best = gen.design, gen.best
    L = [f"# Report\n\n**Task:** {d.task}\n",
         f"**Domain:** {d.profile.name}  |  **Final score:** {best.score if best else 0}/100 "
         f"(before final review)  |  **Stopped:** {gen.stop_reason}  |  **Usage:** {budget.summary()}\n",
         f"## Problem\n{d.problem}\n",
         "## Plan\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(d.steps, 1)) + "\n"]
    if d.revisions:
        L.append("## Redesigns\n" + "\n".join(f"- {r}" for r in d.revisions) + "\n")
    if d.risks:
        L.append("## Risks\n" + "\n".join(f"- {r.get('risk')}: {r.get('mitigation')}" for r in d.risks) + "\n")
    if best and best.rubric_scores:
        L.append("## Rubric (final candidate, median of grader votes)\n"
                 "| criterion | weight | score | votes | note |\n|---|---|---|---|---|")
        L += [f"| {r['criterion']} | {r['weight']} | {r['score']}/10 | "
              f"{', '.join(str(v) for v in r.get('votes', []))} | {r['issue'] or ''} |"
              for r in best.rubric_scores]
        L.append("")
    L.append("## Candidates\n| # | score | grader votes | spread | result |\n|---|---|---|---|---|")
    L += [f"| {c.n} | {c.score} | {', '.join(map(str, c.votes))} | {c.vote_spread} | "
          f"{'kept' if c.kept else 'trashed'} |" for c in gen.history]
    noisy = [c.n for c in gen.history if c.vote_spread > 20]
    if noisy:
        L.append(f"\nGrader votes disagreed by more than 20 points on candidate(s) {noisy}; "
                 "treat those scores as rough.")
    L.append("")
    if d.tool_status:
        L.append("## Tools\n" + "\n".join(f"- {k}: {v}" for k, v in d.tool_status.items()) + "\n")
    L.append("## Final checks\n```\n" + check_text(final_checks) + "\n\n" + verify_text(verify) + "\n```\n")
    if review.get("applied"):
        L.append("## Review fixes applied\n" + "\n".join(
            f"- {e['path']}: {e.get('reason', '')}" for e in review["applied"]) + "\n")
    if review.get("unfixable"):
        L.append("## Known issues\n" + "\n".join(f"- {x}" for x in review["unfixable"]) + "\n")
    if d.notes:
        L.append(f"## Research notes\n{d.notes}\n")
    if d.sources:
        L.append("## Sources\n" + "\n".join(f"{s['n']}. [{s['title'] or s['url']}]({s['url']})"
                                         for s in d.sources) + "\n")
    return "\n".join(L)


def package(files: dict[str, str], report: str, fmt: str, out_dir: str, name: str) -> str:
    """write files + REPORT.md as "folder", "md" (one markdown file) or "zip" (default,
    and the fallback for unknown formats). returns the path written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fmt = (fmt or "zip").lower().lstrip(".")
    if fmt == "folder":
        root = out / name
        for p, body in {**files, "REPORT.md": report}.items():
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            (root / p).write_text(body)
        return str(root)
    if fmt in ("md", "markdown"):
        path = out / f"{name}.md"
        parts = [report, "\n---\n# Files\n"]
        for p, txt in files.items():
            ext = p.rsplit(".", 1)[-1] if "." in p else ""
            parts.append(f"## {p}\n```{ext}\n{txt.rstrip()}\n```\n")
        path.write_text("\n".join(parts))
        return str(path)
    path = out / f"{name}.zip"  # zip is the default and the fallback for unknown formats
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p, body in files.items():
            z.writestr(f"{name}/{p}", body)
        z.writestr(f"{name}/REPORT.md", report)
    return str(path)


def run_finalize(gen: GenResult, llm: LLM, cfg: Config, budget: Budget, output_format: str = "zip",
                 out_dir: str = "agent_output", emit: Emit = noop_emit) -> tuple[str, dict[str, str]]:
    """stage 3. the fix pass is kept only if it lowers the error count. returns
    (package path, final files)."""
    d = gen.design
    files = dict(gen.best.files) if gen.best else {}
    review = Review(applied=[], unfixable=[])
    checks: CheckReport
    verify: list[VerifyResult]

    if files:
        # 1. free checks
        checks = static_check(files)
        verify = run_verify(files, d.verify, d.tool_env)

        # 2. reviewer edits (cheap)
        prompt = (f"TASK:\n{d.task}\n\nRESEARCH NOTES:\n{d.notes or '(none)'}\n\n"
                  f"STATIC CHECKS:\n{check_text(checks)}\n\nVERIFY RUNS:\n{verify_text(verify)}\n\n"
                  f"FILES:\n{render_files(files, cfg.max_render_chars)}")
        review_sys = f"{REVIEW_SYS}\n\n{d.profile.block('rules', 'units')}"
        r = extract_json(llm.complete(budget, cfg.review_model, review_sys, prompt, 1500,
                                      json_mode=True, stage="review").text, {})
        files, applied, skipped = apply_edits(files, r.get("edits", []) or [])
        review = Review(applied=applied, unfixable=[str(x) for x in r.get("unfixable", []) or []])
        emit("finalize", f"review: {len(applied)} fixes applied, {len(skipped)} skipped")

        # 3. targeted fix pass only if real errors remain
        checks = static_check(files)
        verify = run_verify(files, d.verify, d.tool_env)
        broken = [p for p, c in checks.items() if c["errors"]]
        failing = [v for v in verify if not v["ok"] and not v.get("missing")]
        if (broken or failing) and not budget.exhausted():
            targets = {p: files[p] for p in broken} or files
            prompt = (f"TASK:\n{d.task}\n\nFIX ONLY THESE PROBLEMS:\n{check_text(checks)}\n"
                      f"{verify_text(failing)}\n\nFILES:\n{render_files(targets, cfg.max_render_chars)}")
            fixed = parse_files(llm.complete(budget, cfg.worker_model, GEN_SYS, prompt,
                                             cfg.max_out_tokens, stage="final-fix").text)
            if fixed:
                trial = {**files, **fixed}
                t_checks = static_check(trial)
                t_verify = run_verify(trial, d.verify, d.tool_env)
                before = error_count(checks) + len(failing)
                after = error_count(t_checks) + sum(1 for v in t_verify if not v["ok"] and not v.get("missing"))
                if after < before:  # only keep the fix if it actually helped
                    files, checks, verify = trial, t_checks, t_verify
                emit("finalize", f"fix pass: errors {before} -> {after}")
    else:
        checks, verify = {}, []
        review["unfixable"].append("no candidate was produced; see stop reason")

    report = build_report(gen, review, checks, verify, budget)
    path = package(files, report, output_format, out_dir, _slug(d.task))
    emit("finalize", f"packaged -> {path}")
    return path, files
