"""Test doubles shared by the suite: ScriptedLLM, FakeInstaller, FakeSearcher, make_design."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from agent import tools as tools_mod
from agent.contracts import SearchResult, ToolItem
from agent.core import Budget, Reply
from agent.research import Design
from agent.tools import Approve, ToolEnv


def make_design(rubric: list[tuple[str, float]] | None = None, verify: list[str] | None = None) -> Design:
    """A small Design with a known rubric (criterion, weight) and no tools."""
    rubric = rubric or [("correct", 50), ("complete", 30), ("clear", 20)]
    return Design(task="add two numbers", steps=["read input", "add", "print"],
                  rubric=[{"criterion": c, "weight": w, "how_to_check": "x"} for c, w in rubric],
                  verify=verify or [])


class ScriptedLLM:
    """An LLM whose grader replies are scripted vote by vote.

    ``votes`` is a list of {criterion: score} maps, consumed one per grader call.
    Every call is recorded in ``calls`` as (role, stage, temperature, system) so tests
    can assert on how many votes ran and how each was framed.
    """

    def __init__(self, votes: list[dict[str, Any]] | None = None,
                 files: str = "=== FILE: main.py ===\nprint(1 + 2)\n=== END ===",
                 redesign_steps: list[str] | None = None,
                 on_call: Callable[[str], None] | None = None):
        self.votes = list(votes or [])
        self.files = files
        self.redesign_steps = redesign_steps
        self.on_call = on_call
        self.calls: list[tuple[str, str, float | None, str]] = []

    def complete(self, budget: Budget, model: str, system: str, prompt: str, max_tokens: int,
                 json_mode: bool = False, stage: str = "", temperature: float | None = None) -> Reply:
        budget.add(model, {"in": 10, "out": 10}, stage)
        role = system.split("\n", 1)[0].removeprefix("ROLE: ").strip()
        self.calls.append((role, stage, temperature, system))
        if self.on_call:
            self.on_call(role)
        if role == "grader":
            v = self.votes.pop(0)
            return Reply(json.dumps({"scores": [{"criterion": c, "score": s, "issue": f"{c} issue {s}"}
                                                for c, s in v.items()],
                                     "top_issues": [f"top issue from vote {len(self.grader_calls())}"]}))
        if role == "generator":
            return Reply(self.files)
        if role == "redesigner":
            if self.redesign_steps is None:
                return Reply("not json")
            return Reply(json.dumps({"steps": self.redesign_steps, "change_summary": "new approach"}))
        return Reply("{}")

    def grader_calls(self) -> list[tuple[str, str, float | None, str]]:
        return [c for c in self.calls if c[0] == "grader"]


class FakeInstaller:
    """ToolInstaller that installs nothing and records what it was asked for."""

    def __init__(self, status: str = "ok"):
        self.requests: list[list[ToolItem]] = []
        self.status = status

    def ensure(self, items: list[ToolItem], approve: Approve = tools_mod._approve_all,
               emit: Callable[[str, str], None] = lambda s, m: None) -> tuple[ToolEnv, dict[str, str]]:
        self.requests.append(list(items))
        return ToolEnv(), {str(i): self.status for i in items}


class FakeSearcher:
    """WebSearcher with canned results and pages."""
    requires: list[ToolItem] = ["pip:fake-search-lib"]

    def __init__(self, results: list[SearchResult], pages: dict[str, str] | None = None):
        self.results = results
        self.pages = pages or {}
        self.queries: list[str] = []

    def search(self, query: str, n: int) -> list[SearchResult]:
        self.queries.append(query)
        return self.results[:n]

    def fetch(self, url: str) -> str:
        if url not in self.pages:
            raise OSError("offline")
        return self.pages[url]
