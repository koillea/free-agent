"""
modes.py - pick how much pipeline a task needs. free, keyword-based, no llm call.

  answer  plain question, general topic            -> 1 model call, reply in chat, no files
  quick   short task with a deliverable, general   -> no web, 1 grader vote, max 2 candidates, md output
  full    everything else                          -> the whole pipeline

full mode always wins when the task names a field (hardware, circuits, ...), comes with
docs, asks for research/sources/current info, or is long. those need the checks.
force a mode with mode="full" | "quick" | "answer".
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .core import Config
from .domains import DomainProfile

QUESTION_START = ("what", "whats", "what's", "who", "when", "where", "why", "how", "is", "are",
                  "can", "could", "should", "does", "do", "did", "which", "explain", "define",
                  "tell me", "give me a quick", "is it")
MAKE_WORDS = ("write", "make", "create", "build", "draft", "generate", "design", "implement",
              "code", "plan", "compose", "produce", "develop", "outline", "program", "script",
              "rewrite", "convert", "translate a file", "fix this", "refactor")
RESEARCH_WORDS = ("research", "cite", "citation", "citations", "sources", "latest", "current",
                  "currently", "today", "news", "price", "prices", "compare", "comparison",
                  "recent", "2025", "2026", "2027", "statistics", "studies", "references")
LIGHT_DOMAINS = ("general", "technical-writing")

QUICK_CONFIG: dict[str, float | int] = {"web_results": 0, "fetch_pages": 0, "grader_votes": 1,
                "max_candidates": 2, "patience": 1, "target_score": 80.0}


def _has_word(text: str, words: Iterable[str]) -> bool:
    """whole-word match, so 'is' doesn't fire on 'list' and 'code' not on 'decode'."""
    return any(re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", text) for w in words)


def choose_mode(task: str, profile: DomainProfile, docs_dir: str | None = None,
                forced: str | None = None) -> tuple[str, str]:
    """returns (mode, reason). first matching rule wins, in this order:
    forced -> docs given -> specialized domain -> research words -> >40 words (all full);
    a question without a make-word -> answer; <=25 words -> quick; else full."""
    if forced and forced != "auto":
        if forced not in ("full", "quick", "answer"):
            raise ValueError(f"unknown mode {forced!r}; use auto, full, quick or answer")
        return forced, "chosen by user"

    t = task.strip().lower()
    words = len(t.split())
    specialized = not all(p in LIGHT_DOMAINS for p in profile.name.split("+"))

    if docs_dir:
        return "full", "reference docs given"
    if specialized:
        return "full", f"{profile.name} work needs its checks"
    if _has_word(t, RESEARCH_WORDS):
        return "full", "needs research or current info"
    if words > 40:
        return "full", "long task"

    is_question = t.endswith("?") or t.startswith(QUESTION_START)
    if is_question and not _has_word(t, MAKE_WORDS):
        return "answer", "plain question"
    if words <= 25:
        return "quick", "short general task"
    return "full", "default"


def apply_quick(cfg: Config) -> list[str]:
    """shrink cfg to the quick-mode settings in place; returns what changed."""
    changed = []
    for k, v in QUICK_CONFIG.items():
        if getattr(cfg, k) != v:
            changed.append(f"{k}: {getattr(cfg, k)} -> {v}")
            setattr(cfg, k, v)
    return changed


ANSWER_SYS = """ROLE: answerer
Answer the question directly and correctly. Lead with the answer, then at most a
short explanation or example. Use plain words. If you are not sure, say so plainly
instead of guessing. You cannot browse; say so if the question needs current info."""
