"""
research.py - stage 1: draft / research. plans only, never writes the deliverable.

  1. local rag: bm25 over the user's own docs (lab handouts, specs, codebase)
  2. web rag (free): small model writes queries -> ddgs search (fallback: wikipedia + arxiv)
     -> fetch pages -> bm25 keeps only relevant chunks -> small model writes paraphrased notes
  3. design: bigger model turns task + notes into a plan, risks, deliverables and a fixed rubric
  4. tools: every tool the plan names is set up through the ToolInstaller

web access goes through the WebSearcher protocol (search + fetch). pass your own to
Agent(searcher=...) for a paid api, a company intranet, or a canned searcher in tests.
"""

from __future__ import annotations

import html
import json
import math
import re
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

from .contracts import Chunk, RubricItem, SearchResult, Source, ToolItem, to_float
from .core import LLM, Budget, Config, Emit, extract_json, noop_emit
from .domains import DomainProfile
from .tools import Approve, LocalToolInstaller, ToolEnv, ToolInstaller, _approve_all, registry_names

TEXT_EXT = {".txt", ".md", ".rst", ".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".java",
            ".js", ".ts", ".go", ".rs", ".v", ".sv", ".vhd", ".s", ".asm", ".json",
            ".yaml", ".yml", ".toml", ".csv", ".html", ".tex", ".lua", ".sh", ".sql"}


# ---------------------------------------------------------------- local rag

def load_chunks(docs_dir: str | None, chunk_chars: int = 1200) -> list[Chunk]:
    """split every text-like file (TEXT_EXT, <2 MB) under docs_dir into fixed-size chunks."""
    if not docs_dir:
        return []
    chunks: list[Chunk] = []
    for f in sorted(Path(docs_dir).rglob("*")):
        if not f.is_file() or f.suffix.lower() not in TEXT_EXT or f.stat().st_size > 2_000_000:
            continue
        text = f.read_text(errors="ignore")
        for i in range(0, len(text), chunk_chars):
            chunks.append({"src": str(f), "text": text[i:i + chunk_chars]})
    return chunks


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]{2,}", s.lower())


def bm25_top_k(chunks: list[Chunk], query: str, k: int, k1: float = 1.5, b: float = 0.75) -> list[Chunk]:
    """the k chunks that best match query by okapi bm25 (standard k1/b). chunks with no
    query term are never returned, so the result can be shorter than k."""
    if not chunks or k <= 0:
        return []
    docs = [_tokens(c["text"]) for c in chunks]
    avg = sum(map(len, docs)) / len(docs) or 1
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    q = set(_tokens(query))
    scored = []
    for c, d in zip(chunks, docs, strict=True):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        if s > 0:
            scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]


# ---------------------------------------------------------------- free web search

UA = {"User-Agent": "Mozilla/5.0 (free-agent research bot)"}


def _get(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = r.headers.get("Content-Type", "text")
        if not any(t in ctype for t in ("text", "json", "xml")):
            return ""  # skip pdfs, images, binaries
        return str(r.read(1_500_000).decode("utf-8", "ignore"))


def html_to_text(raw: str) -> str:
    """crude but dependency-free: drop script/style/nav blocks and tags, unescape, squash space."""
    raw = re.sub(r"(?is)<(script|style|nav|footer|header|noscript).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


ARXIV_ENTRY_RE = re.compile(r"<entry>.*?<title>(.*?)</title>.*?<id>(.*?)</id>.*?<summary>(.*?)</summary>", re.S)


def web_search(query: str, n: int) -> list[SearchResult]:
    """returns [{title, url, snippet}]. ddgs if installed, else wikipedia + arxiv (no keys).
    never raises: a dead network just means fewer (or no) results."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        res = DDGS().text(query, max_results=n) or []
        return [{"title": r.get("title", ""), "url": r.get("href", ""),
                 "snippet": r.get("body", "")} for r in res if r.get("href")]
    except Exception:
        pass
    out: list[SearchResult] = []
    try:
        q = urllib.parse.quote(query)
        data = json.loads(_get("https://en.wikipedia.org/w/api.php?action=query&list=search"
                               f"&format=json&srlimit={n}&srsearch={q}"))
        for r in data.get("query", {}).get("search", []):
            out.append({"title": r["title"],
                        "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(r["title"].replace(" ", "_")),
                        "snippet": html_to_text(r.get("snippet", ""))})
    except Exception:
        pass
    try:
        q = urllib.parse.quote(query)
        xml = _get(f"https://export.arxiv.org/api/query?search_query=all:{q}&max_results=2")
        for title, link, summ in ARXIV_ENTRY_RE.findall(xml):
            out.append({"title": " ".join(title.split()), "url": link.strip(), "snippet": " ".join(summ.split())})
    except Exception:
        pass
    return out[:n]


class WebSearcher(Protocol):
    """the web seam. `requires` lists tools the installer should set up first."""
    requires: ClassVar[list[ToolItem]]

    def search(self, query: str, n: int) -> list[SearchResult]: ...

    def fetch(self, url: str) -> str:
        """page text (not html) or "" for non-text; may raise on network errors."""
        ...


class DefaultWebSearcher:
    """free: ddgs if installable, else wikipedia + arxiv. no api keys."""
    requires: ClassVar[list[ToolItem]] = ["pip:ddgs"]

    def search(self, query: str, n: int) -> list[SearchResult]:
        return web_search(query, n)

    def fetch(self, url: str) -> str:
        return html_to_text(_get(url))


def gather_web(queries: list[str], cfg: Config, task: str, emit: Emit,
               searcher: WebSearcher | None = None) -> tuple[list[Chunk], list[SearchResult]]:
    """search, fetch top pages, keep only the most relevant chunks. no llm, no cost.
    returns (top chunks for the notes prompt, every unique search result)."""
    searcher = searcher or DefaultWebSearcher()
    results: list[SearchResult] = []
    seen: set[str] = set()
    for q in queries:
        for r in searcher.search(q, cfg.web_results):
            if r["url"] not in seen:
                seen.add(r["url"])
                results.append(r)
    chunks: list[Chunk] = [{"src": r["url"], "text": f"{r['title']}: {r['snippet']}"} for r in results]
    for r in results[:cfg.fetch_pages]:
        try:
            text = searcher.fetch(r["url"])
        except Exception:
            continue
        for i in range(0, min(len(text), 60000), 1200):
            chunks.append({"src": r["url"], "text": text[i:i + 1200]})
    top = bm25_top_k(chunks, task + " " + " ".join(queries), cfg.web_top_k)
    emit("research", f"web: {len(results)} results, {len(chunks)} chunks -> kept {len(top)}")
    return top, results


# ---------------------------------------------------------------- prompts

QUERY_SYS = """ROLE: query-writer
Write 2-3 short web search queries (3-7 words) that would find official docs,
specs, references or prior solutions needed for the task. Do not solve the task.
Reply ONLY JSON: {"queries": ["..."]}"""

RESEARCH_SYS = """ROLE: researcher
You are in the RESEARCH stage. Do NOT solve the task or write any deliverable.
From the numbered excerpts, extract what is needed to solve it well: key concepts,
standards/specs and versions, how others approached it, and known pitfalls.
Rules: paraphrase in your own words; never paste source text or code; tag each
bullet with its excerpt number like [2]; ignore excerpts that are irrelevant or
unreliable; say so if the excerpts disagree.
Reply with a line 'NOTES:' followed by at most 300 words of terse bullets."""

DESIGN_SYS = """ROLE: designer
You are in the DESIGN stage. Plan only. Do NOT write the deliverable itself.
Reply with ONLY this JSON:
{"problem": "the real underlying problem in 1-3 sentences",
 "assumptions": ["..."],
 "steps": ["ordered, concrete implementation steps"],
 "risks": [{"risk": "kink or roadblock", "mitigation": "..."}],
 "deliverables": [{"path": "relative/file.ext", "purpose": "..."}],
 "tools": ["tools needed to build/run/test the deliverable, see TOOLS below"],
 "verify": ["commands run from the deliverable's folder to check it, e.g.
            'python -m pytest -q', 'iverilog -o sim tb.v top.v', 'vvp sim'"],
 "rubric": [{"criterion": "...", "weight": 0, "how_to_check": "..."}]}
Rubric rules: 4-7 criteria, weights sum to 100, each checkable from the output
alone. Always cover correctness, meeting every stated requirement, and domain
quality (e.g. compiles/synthesizes, follows conventions, accurate claims).
TOOLS: each entry is one of
  - a registry name: {registry}
  - shorthand: "pip:<package>", "npm:<package>", "sys:<os package>"
  - for anything else, a full spec: {{"name": "...", "provides": ["exe"],
    "check": "exe --version", "install": [{{"github_release": "owner/repo",
    "asset": "regex using {{os}} {{arch}}"}}], "env": {{"PATH": ["{{root}}/bin"]}}}}
  If the user names a toolchain (e.g. OSS CAD Suite), use it. Only real, free tools.
  Empty list if none are needed.
Verify: 0-4 commands, no shell syntax (no pipes, &&, >), must pass if the output is
correct. Prefer a test file in the deliverables plus a command that runs it.
Keep every string short."""


# ---------------------------------------------------------------- design object

@dataclass
class Design:
    """stage 1's output and stages 2-3's input. the rubric is fixed once made: redesign
    may change `steps`, never the rubric, so candidate scores stay comparable."""
    task: str
    problem: str = ""
    assumptions: list[Any] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    risks: list[dict[str, Any]] = field(default_factory=list)
    deliverables: list[dict[str, Any]] = field(default_factory=list)
    rubric: list[RubricItem] = field(default_factory=list)   # weights sum to ~100
    tools: list[ToolItem] = field(default_factory=list)
    verify: list[str] = field(default_factory=list)
    tool_status: dict[str, str] = field(default_factory=dict)
    tool_env: ToolEnv = field(default_factory=ToolEnv)
    profile: DomainProfile = field(default_factory=DomainProfile)
    notes: str = ""
    sources: list[Source] = field(default_factory=list)
    local_refs: list[str] = field(default_factory=list)
    revisions: list[str] = field(default_factory=list)

    def plan_text(self) -> str:
        """the plan as the generator sees it (goes in its system prompt)."""
        risks = "\n".join(f"- {r.get('risk')} -> {r.get('mitigation')}" for r in self.risks)
        dels = "\n".join(f"- {d.get('path')}: {d.get('purpose')}" for d in self.deliverables)
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1))
        missing = [k for k, v in self.tool_status.items() if not v.startswith(("ok", "installed"))]
        return (f"PROBLEM: {self.problem}\nASSUMPTIONS: {'; '.join(map(str, self.assumptions))}\n"
                f"STEPS:\n{steps}\nRISKS:\n{risks}\nDELIVERABLES:\n{dels}\n"
                f"VERIFY COMMANDS (must pass): {self.verify}\n"
                f"UNAVAILABLE TOOLS (do not depend on these): {missing}\n"
                f"RESEARCH NOTES:\n{self.notes}")

    def rubric_text(self) -> str:
        return "\n".join(f"- {r['criterion']} (weight {r['weight']}): {r.get('how_to_check', '')}"
                         for r in self.rubric)


def merge_profile_rubric(rubric: list[RubricItem], profile: DomainProfile) -> list[RubricItem]:
    """force the domain's criteria into the rubric at their stated weights;
    the designer's own criteria share whatever weight is left."""
    have = {r["criterion"].lower() for r in rubric}
    forced = [r.copy() for r in profile.rubric if r.get("criterion", "").lower() not in have]
    if not forced:
        return rubric
    forced_w = min(sum(to_float(r.get("weight", 10), 10) for r in forced), 60)  # keep 40+ for task criteria
    scale = (100 - forced_w) / 100
    out = [_reweight(r, round(r["weight"] * scale, 1)) for r in rubric]
    total = sum(to_float(r.get("weight", 10), 10) for r in forced) or 1
    out += [_reweight(r, round(forced_w * to_float(r.get("weight", 10), 10) / total, 1)) for r in forced]
    return out


def _reweight(r: RubricItem, weight: float) -> RubricItem:
    out = r.copy()
    out["weight"] = weight
    return out


def _normalize_rubric(raw: Any) -> list[RubricItem]:
    """clean the designer's rubric: drop non-criteria, fall back to a generic rubric if
    nothing is left, and rescale weights to sum to 100 (missing/zero/non-numeric weights
    get an equal share). mutates and returns the criterion dicts."""
    rubric: list[dict[str, Any]] = [r for r in (raw if isinstance(raw, list) else [])
                                    if isinstance(r, dict) and r.get("criterion")]
    if not rubric:
        rubric = [{"criterion": "correctness", "weight": 50, "how_to_check": "no errors"},
                  {"criterion": "meets all requirements", "weight": 35, "how_to_check": "each ask covered"},
                  {"criterion": "clarity", "weight": 15, "how_to_check": "readable, organized"}]
    given = [max(to_float(r.get("weight", 0)), 0) for r in rubric]
    share = (sum(given) or len(rubric)) / len(rubric)   # missing weights get the average
    filled = [w or share for w in given]
    total = sum(filled)
    for r, w in zip(rubric, filled, strict=True):
        r["criterion"] = str(r["criterion"])
        r["weight"] = round(100 * w / total, 1)
    return cast(list[RubricItem], rubric)


# ---------------------------------------------------------------- stage entry

def run_research(task: str, llm: LLM, cfg: Config, budget: Budget,
                 docs_dir: str | None = None, context: str = "",
                 emit: Emit = noop_emit, approve: Approve = _approve_all,
                 profile: DomainProfile | None = None, searcher: WebSearcher | None = None,
                 installer: ToolInstaller | None = None) -> Design:
    """stage 1. plans only: never writes the deliverable. web is skipped when
    cfg.web_results == 0 (offline / quick mode)."""
    profile = profile or DomainProfile()
    searcher = searcher or DefaultWebSearcher()
    installer = installer or LocalToolInstaller()
    # 1. local rag (free, no llm)
    local = bm25_top_k(load_chunks(docs_dir), task + " " + context, cfg.local_top_k)
    emit("research", f"local rag: {len(local)} chunks")

    # 2. web rag (free search; small model only writes queries and notes)
    web: list[Chunk] = []
    results: list[SearchResult] = []
    if cfg.web_results > 0:
        if searcher.requires:  # default: the free ddgs lib; it falls back to wikipedia/arxiv
            installer.ensure(list(searcher.requires), approve, emit)
        q = extract_json(llm.complete(budget, cfg.research_model,
                                      f"{QUERY_SYS}\n{profile.block('search')}", f"TASK:\n{task}",
                                      200, json_mode=True, stage="queries").text, {})
        queries = [x for x in q.get("queries", []) if isinstance(x, str)][:3] or [task[:100]]
        web, results = gather_web(queries, cfg, task, emit, searcher)

    notes, sources = "", cast(list[Source], [])
    refs = [(c["src"], c["text"]) for c in local] + [(c["src"], c["text"]) for c in web]
    if refs:
        srcs = list(dict.fromkeys(src for src, _ in refs))
        excerpts = "\n\n".join(f"[{srcs.index(src) + 1}] ({src})\n{text}" for src, text in refs)
        prompt = f"TASK:\n{task}\n\nEXCERPTS:\n{excerpts}"
        if context:
            prompt += f"\n\nCHAT CONTEXT:\n{context}"
        r = llm.complete(budget, cfg.research_model, RESEARCH_SYS, prompt, 900, stage="research")
        notes = r.text.rsplit("NOTES:", 1)[-1].strip()
        titles = {x["url"]: x["title"] for x in results}
        sources = [Source(n=i + 1, url=u, title=titles.get(u, Path(u).name)) for i, u in enumerate(srcs)]
        emit("research", f"notes: {len(notes.split())} words from {len(sources)} sources")

    # 3. design + rubric (strong model, small input: task + notes only)
    prompt = f"TASK:\n{task}\n\nRESEARCH NOTES:\n{notes or '(none)'}"
    if context:
        prompt += f"\n\nCHAT CONTEXT:\n{context}"
    system = DESIGN_SYS.replace("{registry}", ", ".join(registry_names())).replace("{{", "{").replace("}}", "}")
    dom = profile.block("rules", "style", "units", "tools")
    if dom:
        system += f"\n\nDOMAIN: {profile.name}. The plan must satisfy:\n{dom}"
    r = llm.complete(budget, cfg.design_model, system, prompt, 2000, json_mode=True, stage="design")
    d = extract_json(r.text, {})

    design = Design(
        task=task,
        problem=d.get("problem", task),
        assumptions=d.get("assumptions", []),
        steps=d.get("steps", []),
        risks=d.get("risks", []),
        deliverables=d.get("deliverables", []),
        rubric=merge_profile_rubric(_normalize_rubric(d.get("rubric", [])), profile),
        notes=notes,
        sources=sources,
        local_refs=sorted({c["src"] for c in local}),
        profile=profile,
    )
    design.tools = [t for t in (d.get("tools") or []) if isinstance(t, (str, dict))][:8]
    design.verify = [str(x) for x in d.get("verify", []) or [] if str(x).strip()][:4]
    emit("design", f"{len(design.steps)} steps, {len(design.rubric)} rubric criteria, "
                   f"{len(design.tools)} tools, {len(design.verify)} verify cmds")

    # 4. configure every tool the plan needs (general protocol in tools.py)
    design.tool_env, design.tool_status = installer.ensure(design.tools, approve, emit)
    return design
