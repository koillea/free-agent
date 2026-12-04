"""Shared fixtures and helpers for the free-agent test suite.

Everything here is offline: no network, no Ollama, no real downloads, no installs.
``FakeLLM`` (from ``agent.core``) drives the end-to-end tests; ``ScriptedLLM`` below
gives exact control over grader votes for the grading-math tests. ``FakeInstaller``
and ``FakeSearcher`` stand in for the tool and web seams. They live in helpers.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent import Config, FakeLLM
from agent import tools as tools_mod
from agent.core import Budget


@pytest.fixture(autouse=True)
def isolated_tools_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the tool cache at a temp dir so no test reads or writes ./.agent_tools."""
    d = tmp_path / "agent_tools"
    monkeypatch.setattr(tools_mod, "TOOLS_DIR", d)
    monkeypatch.setattr(tools_mod, "MANIFEST", d / "manifest.json")
    monkeypatch.delenv("AGENT_TOOL_REGISTRY", raising=False)
    monkeypatch.delenv("AGENT_DOMAIN_PROFILES", raising=False)
    return d


@pytest.fixture
def cfg() -> Config:
    """A fresh default Config for each test."""
    return Config()


@pytest.fixture
def budget(cfg: Config) -> Budget:
    """A fresh Budget bound to the default Config."""
    return Budget(cfg)


@pytest.fixture
def fake_llm() -> FakeLLM:
    """The offline stand-in model."""
    return FakeLLM()
