"""
core.py - shared pieces for every stage: config, budget, free llm adapters, parsing, checks.
no ui code and no paid apis. stdlib only.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

Emit = Callable[[str, str], None]


# ---------------------------------------------------------------- config

@dataclass
class Config:
    # free local models via ollama (ollama pull qwen3:4b && ollama pull qwen3:8b)
    # small model reads/grades, bigger model only where quality is made
    research_model: str = "qwen3:4b"
    design_model: str = "qwen3:8b"
    worker_model: str = "qwen3:8b"
    grader_model: str = "qwen3:4b"
    review_model: str = "qwen3:4b"
    num_ctx: int = 16384             # ollama context window per call
    think: bool = False              # qwen3 thinking mode burns tokens/time; off by default

    # research
    web_results: int = 5             # 0 = offline / no web
    fetch_pages: int = 3             # how many result pages to actually read
    local_top_k: int = 6             # chunks pulled from your own docs
    web_top_k: int = 6               # chunks kept from fetched pages

    # generate loop
    target_score: float = 85.0       # out of 100, "up to standard"
    min_gain: float = 2.0            # a candidate must beat the best by this much
    max_candidates: int = 5
    patience: int = 2                # consecutive trashed candidates before early stop
    grader_votes: int = 3            # independent grader calls per candidate (median wins)
    vote_agree: float = 5.0          # if the first 2 votes are this close, skip the rest

    # limits (free != unlimited: these cap runtime and free-tier rate limits)
    max_total_tokens: int = 250_000
    finalize_reserve: float = 0.15   # fraction of token budget held back for finalize
    max_runtime_s: int = 1800
    max_out_tokens: int = 6000
    max_render_chars: int = 40000    # cap on files shown to grader/reviewer


# ---------------------------------------------------------------- budget

class Budget:
    """tracks tokens + wall time. free models cost time, not money."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tokens = 0
        self.start = time.time()
        self.calls: list[dict] = []

    def add(self, model: str, usage: dict, stage: str = ""):
        n = usage.get("in", 0) + usage.get("out", 0)
        self.tokens += n
        self.calls.append({"stage": stage, "model": model, **usage})

    def elapsed(self) -> float:
        return time.time() - self.start

    def exhausted(self, reserve_frac: float = 0.0) -> bool:
        limit = self.cfg.max_total_tokens * (1 - reserve_frac)
        return self.tokens >= limit or self.elapsed() >= self.cfg.max_runtime_s

    def summary(self) -> dict:
        return {"tokens": self.tokens, "calls": len(self.calls),
                "seconds": round(self.elapsed(), 1)}


# ---------------------------------------------------------------- llm adapters

@dataclass
class Reply:
    text: str
    sources: list[dict] = field(default_factory=list)


class LLM(Protocol):
    def complete(self, budget: Budget, model: str, system: str, prompt: str,
                 max_tokens: int, json_mode: bool = False, stage: str = "",
                 temperature: float | None = None) -> Reply: ...


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _post(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class OllamaLLM:
    """free + local. install ollama, then `ollama pull qwen3:8b`. stdlib only."""

    def __init__(self, host: str = "http://localhost:11434", cfg: Config | None = None,
                 timeout: int = 600):
        self.host = host.rstrip("/")
        self.cfg = cfg or Config()
        self.timeout = timeout

    def complete(self, budget, model, system, prompt, max_tokens, json_mode=False, stage="",
                 temperature=None):
        temp = temperature if temperature is not None else (0.2 if json_mode else 0.4)
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            "stream": False,
            "think": self.cfg.think,
            "options": {"num_ctx": self.cfg.num_ctx, "num_predict": max_tokens,
                        "temperature": temp},
        }
        if json_mode:
            payload["format"] = "json"
        r = _post(f"{self.host}/api/chat", payload, {}, self.timeout)
        text = THINK_RE.sub("", r.get("message", {}).get("content", "")).strip()
        budget.add(model, {"in": r.get("prompt_eval_count", len(system + prompt) // 4),
                           "out": r.get("eval_count", len(text) // 4)}, stage)
        return Reply(text)


class OpenAICompatLLM:
    """any free openai-compatible endpoint: lm studio, llama.cpp server, vllm,
    or free hosted tiers (e.g. groq, openrouter ':free' models). stdlib only."""

    def __init__(self, base_url: str, api_key: str = "", timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, budget, model, system, prompt, max_tokens, json_mode=False, stage="",
                 temperature=None):
        temp = temperature if temperature is not None else (0.2 if json_mode else 0.4)
        payload = {"model": model, "max_tokens": max_tokens, "temperature": temp,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": prompt}]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = _post(f"{self.base_url}/chat/completions", payload, headers, self.timeout)
        text = THINK_RE.sub("", r["choices"][0]["message"].get("content") or "").strip()
        u = r.get("usage") or {}
        budget.add(model, {"in": u.get("prompt_tokens", len(system + prompt) // 4),
                           "out": u.get("completion_tokens", len(text) // 4)}, stage)
        return Reply(text)


class FakeLLM:
    """offline stand-in: lets you wire up a ui and test the pipeline instantly."""

    def __init__(self, grade_sequence=(62, 58, 91), jitter=(0, 10, -1, 1, 0)):
        self.grades = list(grade_sequence)   # base score per candidate
        self.jitter = list(jitter)           # per-vote noise, exercises the median
        self.n_gen = 0
        self.n_vote = 0

    def complete(self, budget, model, system, prompt, max_tokens, json_mode=False, stage="",
                 temperature=None):
        budget.add(model, {"in": len(system + prompt) // 4, "out": 50}, stage)
        role = system.split("\n", 1)[0]
        if "answerer" in role:
            return Reply("20% of 80 is 16.")
        if "researcher" in role:
            return Reply("NOTES:\n- fake note about the domain [1]\n- common pitfall: off-by-one [2]")
        if "redesigner" in role:
            return Reply(json.dumps({"steps": ["validate input", "compute", "print result"],
                                     "change_summary": "added validation first"}))
        if "designer" in role:
            return Reply(json.dumps({
                "problem": "fake inner problem",
                "assumptions": ["python 3.10+"],
                "steps": ["parse input", "compute", "print result"],
                "risks": [{"risk": "bad input", "mitigation": "validate"}],
                "deliverables": [{"path": "main.py", "purpose": "solution"},
                                 {"path": "NOTES.md", "purpose": "explanation"}],
                "rubric": [{"criterion": "correct", "weight": 50, "how_to_check": "logic"},
                           {"criterion": "complete", "weight": 30, "how_to_check": "all parts"},
                           {"criterion": "clear", "weight": 20, "how_to_check": "readable"}],
            }))
        if "generator" in role:
            self.n_gen += 1
            self.n_vote = 0
            return Reply("=== FILE: main.py ===\nprint('hello wrold')\n=== END ===\n"
                         "=== FILE: NOTES.md ===\n# notes\nsimple demo.\n=== END ===")
        if "grader" in role:
            base = self.grades[min(self.n_gen, len(self.grades)) - 1]
            g = base + self.jitter[self.n_vote % len(self.jitter)]
            self.n_vote += 1
            s = max(0, min(10, round(g / 10)))
            return Reply(json.dumps({
                "scores": [{"criterion": c, "score": s, "issue": "" if s >= 9 else "needs work"}
                           for c in ("correct", "complete", "clear")],
                "top_issues": [] if s >= 9 else ["handle edge cases"]}))
        if "redesigner" in role:
            return Reply(json.dumps({"steps": ["validate input", "compute", "print result"],
                                     "change_summary": "added validation first"}))
        if "reviewer" in role:
            return Reply(json.dumps({"edits": [{"path": "main.py", "find": "wrold",
                                                "replace": "world", "reason": "typo"}],
                                     "unfixable": []}))
        return Reply("")


# ---------------------------------------------------------------- parsing

FILE_RE = re.compile(r"^=== FILE: (.+?) ===\n(.*?)\n?=== END ===", re.S | re.M)


def safe_path(p: str) -> str | None:
    p = p.strip().replace("\\", "/").lstrip("/")
    if not p or any(part in ("..", "") for part in p.split("/")):
        return None
    return p


def parse_files(text: str) -> dict[str, str]:
    out = {}
    for path, body in FILE_RE.findall(text):
        sp = safe_path(path)
        if sp:
            out[sp] = body.rstrip() + "\n"
    return out


def render_files(files: dict[str, str], limit: int | None = None) -> str:
    parts, total = [], 0
    for path, body in files.items():
        block = f"=== FILE: {path} ===\n{body.rstrip()}\n=== END ==="
        if limit and total + len(block) > limit:
            parts.append(f"=== FILE: {path} === [truncated for length]")
            continue
        parts.append(block)
        total += len(block)
    return "\n".join(parts)


def extract_json(text: str, default):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return default
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return default


def noop_emit(stage: str, msg: str):
    pass


# ---------------------------------------------------------------- static checks (free)

BRACKET_EXT = {".c", ".h", ".cpp", ".hpp", ".cc", ".java", ".js", ".ts", ".go", ".rs",
               ".cs", ".v", ".sv", ".lua", ".json"}
PLACEHOLDER_RE = re.compile(r"\b(TODO|FIXME|TBD|lorem ipsum)\b|your code here", re.I)


def _strip_strings_comments(src: str, ext: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    src = re.sub(r"\"(\\.|[^\"\\\n])*\"", "", src)
    if ext not in (".v", ".sv", ".rs"):  # 4'b0101 and 'a lifetimes are not strings
        src = re.sub(r"'(\\.|[^'\\\n])*'", "", src)
    return src


def static_check(files: dict[str, str]) -> dict[str, dict[str, list[str]]]:
    """syntax errors = errors, placeholders = warnings. no llm, no cost."""
    import ast
    report = {}
    for path, body in files.items():
        errs, warns = [], []
        ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
        if ext == ".py":
            try:
                ast.parse(body)
            except SyntaxError as e:
                errs.append(f"python syntax error line {e.lineno}: {e.msg}")
        if ext == ".json":
            try:
                json.loads(body)
            except json.JSONDecodeError as e:
                errs.append(f"invalid json line {e.lineno}: {e.msg}")
        if ext in BRACKET_EXT:
            s = _strip_strings_comments(body, ext)
            for o, c in ("()", "[]", "{}"):
                if s.count(o) != s.count(c):
                    errs.append(f"unbalanced '{o}{c}': {s.count(o)} vs {s.count(c)}")
        if not body.strip():
            errs.append("file is empty")
        for m in PLACEHOLDER_RE.finditer(body):
            warns.append(f"placeholder near: {body[max(0, m.start()-20):m.end()+20]!r}")
            break
        if errs or warns:
            report[path] = {"errors": errs, "warnings": warns}
    return report


def check_text(report: dict) -> str:
    if not report:
        return "all automated checks passed"
    lines = []
    for p, r in report.items():
        lines += [f"{p}: ERROR {e}" for e in r["errors"]]
        lines += [f"{p}: warning {w}" for w in r["warnings"]]
    return "\n".join(lines)


def error_count(report: dict) -> int:
    return sum(len(r["errors"]) for r in report.values())
