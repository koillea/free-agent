"""Tests for agent.research: local RAG, html cleanup and rubric normalization.

Only the offline, network-free helpers are exercised here (BM25, chunking,
HTML-to-text, rubric math and the Design container). The web-search path is
covered indirectly: with web_results=0 it is skipped entirely.
"""
from __future__ import annotations

from agent.core import Budget, Config, FakeLLM
from agent.domains import DomainProfile
from agent.research import (
    Design,
    _normalize_rubric,
    bm25_top_k,
    html_to_text,
    load_chunks,
    merge_profile_rubric,
    run_research,
)

# ---------------------------------------------------------------- BM25 / RAG

def test_bm25_ranks_relevant_chunk_first() -> None:
    chunks = [
        {"src": "a", "text": "the cat sat on the mat"},
        {"src": "b", "text": "quantum chromodynamics and gluons"},
        {"src": "c", "text": "a cat and a dog play"},
    ]
    top = bm25_top_k(chunks, "cat", k=2)
    assert top
    assert all("cat" in c["text"] for c in top)


def test_bm25_empty_inputs() -> None:
    assert bm25_top_k([], "q", k=5) == []
    assert bm25_top_k([{"src": "a", "text": "x"}], "q", k=0) == []


def test_load_chunks_reads_text_files(tmp_path) -> None:
    (tmp_path / "a.md").write_text("# spec\n" + "x" * 2500)
    (tmp_path / "pic.png").write_bytes(b"\x89PNG")  # skipped: not a text ext
    chunks = load_chunks(str(tmp_path), chunk_chars=1000)
    assert len(chunks) >= 2  # 2500+ chars split into multiple chunks
    assert all(c["src"].endswith("a.md") for c in chunks)


def test_load_chunks_none_dir() -> None:
    assert load_chunks(None) == []


# ---------------------------------------------------------------- html

def test_html_to_text_strips_tags_and_scripts() -> None:
    raw = "<html><script>evil()</script><p>Hello &amp; welcome</p></html>"
    text = html_to_text(raw)
    assert "Hello & welcome" in text
    assert "evil" not in text


# ---------------------------------------------------------------- rubric math

def test_normalize_rubric_rescales_to_100() -> None:
    rubric = [
        {"criterion": "a", "weight": 1},
        {"criterion": "b", "weight": 3},
    ]
    out = _normalize_rubric(rubric)
    assert sum(r["weight"] for r in out) == 100
    assert out[1]["weight"] > out[0]["weight"]


def test_normalize_rubric_supplies_default_when_empty() -> None:
    out = _normalize_rubric([])
    assert out
    assert sum(r["weight"] for r in out) == 100


def test_merge_profile_rubric_forces_domain_criteria() -> None:
    rubric = [{"criterion": "correct", "weight": 100, "how_to_check": "x"}]
    profile = DomainProfile(
        name="hw",
        rubric=[{"criterion": "synthesizes", "weight": 20, "how_to_check": "yosys"}],
    )
    merged = merge_profile_rubric(rubric, profile)
    names = {r["criterion"].lower() for r in merged}
    assert "synthesizes" in names and "correct" in names
    assert sum(r["weight"] for r in merged) == 100


def test_merge_profile_rubric_noop_when_already_present() -> None:
    rubric = [{"criterion": "synthesizes", "weight": 100}]
    profile = DomainProfile(name="hw", rubric=[{"criterion": "synthesizes", "weight": 20}])
    assert merge_profile_rubric(rubric, profile) == rubric


# ---------------------------------------------------------------- Design

def test_design_plan_and_rubric_text() -> None:
    d = Design(
        task="t",
        problem="p",
        steps=["one", "two"],
        risks=[{"risk": "r", "mitigation": "m"}],
        deliverables=[{"path": "main.py", "purpose": "sol"}],
        rubric=[{"criterion": "correct", "weight": 100, "how_to_check": "logic"}],
    )
    pt = d.plan_text()
    assert "PROBLEM: p" in pt and "1. one" in pt
    assert "correct (weight 100)" in d.rubric_text()


# ---------------------------------------------------------------- full stage, offline

def test_run_research_offline_produces_design() -> None:
    cfg = Config()
    cfg.web_results = 0  # no network
    budget = Budget(cfg)
    design = run_research("write a function that adds two numbers", FakeLLM(), cfg, budget)
    assert isinstance(design, Design)
    assert design.rubric
    assert sum(r["weight"] for r in design.rubric) == 100
    assert design.steps


# ---------------------------------------------------------------- web path, via the searcher seam

def test_gather_web_dedupes_fetches_and_keeps_relevant_chunks() -> None:
    from agent.research import gather_web
    from tests.helpers import FakeSearcher

    cfg = Config()
    cfg.fetch_pages = 1
    results = [{"title": "A", "url": "https://a.org", "snippet": "verilog adder"},
               {"title": "B", "url": "https://b.org", "snippet": "cooking pasta"}]
    s = FakeSearcher(results, pages={"https://a.org": "verilog carry adder design " * 100})
    top, res = gather_web(["q1", "q2"], cfg, "verilog adder", lambda st, m: None, s)
    assert [r["url"] for r in res] == ["https://a.org", "https://b.org"]   # q2's duplicates dropped
    assert s.queries == ["q1", "q2"]
    assert top and all(c["src"] == "https://a.org" for c in top)          # pasta is never relevant


def test_gather_web_survives_fetch_errors() -> None:
    from agent.research import gather_web
    from tests.helpers import FakeSearcher

    s = FakeSearcher([{"title": "A", "url": "https://down.org", "snippet": "adder"}], pages={})
    top, res = gather_web(["q"], Config(), "adder", lambda st, m: None, s)
    assert len(res) == 1 and top == [{"src": "https://down.org", "text": "A: adder"}]


def test_run_research_numbers_sources_local_first(tmp_path) -> None:
    from tests.helpers import FakeInstaller, FakeSearcher

    (tmp_path / "lab.md").write_text("the adder must use a carry lookahead design")
    cfg = Config()
    s = FakeSearcher([{"title": "Web", "url": "https://w.org", "snippet": "adder lookahead"}])
    d = run_research("design an adder with lookahead", FakeLLM(), cfg, Budget(cfg),
                     docs_dir=str(tmp_path), searcher=s, installer=FakeInstaller())
    assert [src["n"] for src in d.sources] == [1, 2]
    assert d.sources[0]["url"].endswith("lab.md")
    assert d.sources[1] == {"n": 2, "url": "https://w.org", "title": "Web"}
    assert d.local_refs == [str(tmp_path / "lab.md")]
    assert d.notes.startswith("- fake note")


def test_run_research_offline_never_touches_the_searcher() -> None:
    from tests.helpers import FakeInstaller, FakeSearcher

    cfg = Config()
    cfg.web_results = 0
    s = FakeSearcher([])
    inst = FakeInstaller()
    run_research("t", FakeLLM(), cfg, Budget(cfg), searcher=s, installer=inst)
    assert s.queries == [] and inst.requests == [[]]


def test_normalize_rubric_survives_non_numeric_weights() -> None:
    out = _normalize_rubric([{"criterion": "a", "weight": "high"}, {"criterion": "b", "weight": 50},
                             {"criterion": "c", "weight": None}, "junk", {"weight": 10}])
    assert [r["criterion"] for r in out] == ["a", "b", "c"]
    assert abs(sum(r["weight"] for r in out) - 100) < 0.5


def test_normalize_rubric_non_list_falls_back_to_default() -> None:
    out = _normalize_rubric("correctness and clarity")
    assert [r["criterion"] for r in out] == ["correctness", "meets all requirements", "clarity"]


def test_merge_profile_rubric_caps_domain_share_at_60() -> None:
    rubric = [{"criterion": "task", "weight": 100.0}]
    profile = DomainProfile(name="p", rubric=[{"criterion": f"d{i}", "weight": 30} for i in range(4)])
    merged = merge_profile_rubric(rubric, profile)
    assert merged[0]["weight"] == 40.0
    assert sum(r["weight"] for r in merged[1:]) == 60.0


def test_design_rubric_is_merged_with_builtin_domain_rules() -> None:
    from agent.domains import resolve_domain

    cfg = Config()
    cfg.web_results = 0
    prof = resolve_domain("digital-hardware", "")
    d = run_research("alu", FakeLLM(), cfg, Budget(cfg), profile=prof)
    names = {r["criterion"].lower() for r in d.rubric}
    assert {r["criterion"].lower() for r in prof.rubric} <= names
    assert abs(sum(r["weight"] for r in d.rubric) - 100) < 0.5


def test_missing_weight_gets_average_share_and_total_stays_100() -> None:
    # used to give {a: 100, b: 50}: a 150-point rubric, so scores could pass 100
    out = _normalize_rubric([{"criterion": "a", "weight": 50}, {"criterion": "b"}])
    assert [r["weight"] for r in out] == [66.7, 33.3]


def test_all_zero_weights_split_evenly() -> None:
    out = _normalize_rubric([{"criterion": c, "weight": 0} for c in "abcd"])
    assert [r["weight"] for r in out] == [25.0] * 4
