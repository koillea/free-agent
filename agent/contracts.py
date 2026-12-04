"""
contracts.py - the typed shapes that pass between stages, and the three swappable seams.

Data shapes (TypedDicts: plain dicts at runtime, so JSON in/out stays free):

    RubricItem    research -> generate -> finalize   one weighted criterion
    RubricRow     generate -> finalize               a criterion's median score + raw votes
    Chunk         research                           a piece of text with where it came from
    SearchResult  WebSearcher -> research            one web hit
    Source        research -> finalize               a numbered citation in REPORT.md
    VerifyResult  tools.run_verify -> generate/finalize
    FileReport    core.static_check -> generate/finalize
    Edit          reviewer -> finalize.apply_edits

Seams (Protocols: anything with the right methods fits, no subclassing needed):

    LLM            core.LLM              OllamaLLM, OpenAICompatLLM, FakeLLM
    WebSearcher    research.WebSearcher  DefaultWebSearcher (ddgs -> wikipedia/arxiv), or your own
    ToolInstaller  tools.ToolInstaller   LocalToolInstaller (./.agent_tools), or your own

Stdlib only. Nothing here does work; it only names shapes so mypy can check the hand-offs.
"""

from __future__ import annotations

import math
from typing import Any, TypedDict

# A tool request from the designer or a profile: a registry name / shorthand string
# ("iverilog", "pip:numpy") or a full llm-written spec dict.
ToolItem = str | dict[str, Any]


class _RubricBase(TypedDict):
    criterion: str
    weight: float


class RubricItem(_RubricBase, total=False):
    how_to_check: str


class RubricRow(TypedDict):
    criterion: str
    weight: float
    score: float            # median of the votes, 0-10
    votes: list[float]      # every grader vote for this criterion
    issue: str              # issue text from the vote closest to the median


class Chunk(TypedDict):
    src: str                # file path or url
    text: str


class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str


class Source(TypedDict):
    n: int                  # citation number used in research notes, e.g. [2]
    url: str
    title: str


class _VerifyBase(TypedDict):
    cmd: str
    ok: bool
    out: str


class VerifyResult(_VerifyBase, total=False):
    missing: bool           # program not installed: reported, but not counted as a failure


class FileReport(TypedDict):
    errors: list[str]
    warnings: list[str]


# path -> report, only for files with at least one error or warning
CheckReport = dict[str, FileReport]


class Edit(TypedDict, total=False):
    path: str
    find: str
    replace: str
    reason: str


class Usage(TypedDict):
    tokens: int
    calls: int
    seconds: float


def to_float(x: Any, default: float = 0.0) -> float:
    """float(x), or `default` when a model wrote something that isn't a finite number
    ("high", None, "NaN", "inf"). NaN matters: min(10, nan) is 10, so an unchecked
    "NaN" score would silently grade as a perfect 10."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default
