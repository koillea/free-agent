"""
pipeline.py - the one entry point a chat ui needs.

    from agent import Agent
    agent = Agent()                                    # free local models via ollama
    res = agent.run("write a 4-bit alu in verilog with a testbench, simulate with oss cad suite",
                    on_event=lambda stage, msg: ui.status(stage, msg))
    ui.reply(res.message)                              # markdown summary for the chat
    ui.attach(res.package_path)                        # zip / folder / md

stages: research (plan + rubric + tools) -> generate (candidates vs rubric) -> finalize (screen + package)
modes (modes.py): answer (1 call, chat reply) | quick (light pipeline) | full. auto-picked per task.

three seams, each a small protocol, each optional:
    Agent(llm=..., searcher=..., installer=...)
    llm        core.LLM               default OllamaLLM (FakeLLM for offline tests)
    searcher   research.WebSearcher   default DefaultWebSearcher (free search)
    installer  tools.ToolInstaller    default LocalToolInstaller (./.agent_tools)
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

from .contracts import Usage
from .core import LLM, Budget, Config, Emit, OllamaLLM, noop_emit
from .domains import apply_config, resolve_domain
from .finalize import run_finalize
from .generate import run_generate
from .modes import ANSWER_SYS, apply_quick, choose_mode
from .research import DefaultWebSearcher, WebSearcher, run_research
from .tools import Approve, LocalToolInstaller, ToolInstaller, _approve_all, ensure_models


@dataclass
class AgentResult:
    """everything a chat ui needs. ok is False on error, or when a full/quick run produced
    no files; `message` is always ready to post."""
    ok: bool
    package_path: str = ""
    score: float = 0.0
    domain: str = ""
    mode: str = ""
    stop_reason: str = ""
    files: list[str] = field(default_factory=list)
    usage: Usage | dict[str, Any] = field(default_factory=dict)
    error: str = ""
    message: str = ""        # ready-to-post markdown for any chat ui

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    """reusable: one Agent can run many tasks; each run gets its own copy of the config."""

    def __init__(self, llm: LLM | None = None, config: Config | None = None,
                 approve: Approve | None = None, ollama_host: str = "http://localhost:11434",
                 searcher: WebSearcher | None = None, installer: ToolInstaller | None = None):
        self.cfg = config or Config()
        self.llm: LLM = llm or OllamaLLM(ollama_host, self.cfg)
        self.approve = approve or _approve_all     # swap for a ui confirm dialog
        self.ollama_host = ollama_host
        self.searcher: WebSearcher = searcher or DefaultWebSearcher()
        self.installer: ToolInstaller = installer or LocalToolInstaller()

    def run(self, task: str, docs_dir: str | None = None, output_format: str | None = None,
            out_dir: str = "agent_output", context: str = "", domain: str | None = None,
            mode: str = "auto", on_event: Emit | None = None) -> AgentResult:
        """run one task end to end. never raises: errors come back as ok=False with
        `error` set. domain: profile name(s) like "embedded-iot+software", else detected.
        mode: auto | full | quick | answer. context: earlier chat, for follow-ups."""
        emit = on_event or noop_emit
        cfg = copy.deepcopy(self.cfg)  # profile overrides apply to this run only
        budget = Budget(cfg)
        try:
            profile = resolve_domain(domain, task)
            changed = apply_config(profile, cfg)
            emit("domain", f"{profile.name}" + (f" (config: {', '.join(changed)})" if changed else ""))
            mode, why = choose_mode(task, profile, docs_dir, mode)
            emit("mode", f"{mode} ({why})" + (f": {', '.join(apply_quick(cfg))}" if mode == "quick" else ""))

            if isinstance(self.llm, OllamaLLM):
                models = ([cfg.worker_model] if mode == "answer" else
                          [cfg.research_model, cfg.design_model, cfg.worker_model,
                           cfg.grader_model, cfg.review_model])
                st = ensure_models(models, self.ollama_host, self.approve, emit)
                bad = {m: s for m, s in st.items() if s.startswith("failed")}
                if bad:
                    raise RuntimeError(f"models unavailable: {bad}")

            if mode == "answer":
                prompt = (f"EARLIER CONVERSATION:\n{context}\n\n" if context else "") + f"QUESTION:\n{task}"
                text = self.llm.complete(budget, cfg.worker_model, ANSWER_SYS, prompt, 1200,
                                         stage="answer").text.strip()
                return AgentResult(bool(text), "", 0.0, profile.name, "answer", "answered directly",
                                   [], budget.summary(), message=text or "**No answer was produced.**")

            output_format = output_format or ("md" if mode == "quick" else "zip")
            emit("stage", "1/3 research + design")
            design = run_research(task, self.llm, cfg, budget, docs_dir, context, emit,
                                  self.approve, profile, self.searcher, self.installer)

            emit("stage", "2/3 generate")
            gen = run_generate(design, self.llm, cfg, budget, emit)

            emit("stage", "3/3 finalize")
            path, files = run_finalize(gen, self.llm, cfg, budget, output_format, out_dir, emit)

            score = gen.best.score if gen.best else 0.0
            msg = (f"**Done** - score {score:.0f}/100 ({gen.stop_reason}). Domain: {profile.name}.\n\n"
                   f"Files: {', '.join(files) or 'none'}\n\n"
                   f"Package: `{path}` (includes a report with plan, rubric, checks and sources)\n\n"
                   f"Usage: {budget.summary()['tokens']:,} tokens, {budget.summary()['seconds']}s")
            return AgentResult(bool(files), path, score, profile.name, mode, gen.stop_reason,
                               list(files), budget.summary(), message=msg)
        except Exception as e:
            emit("error", str(e))
            return AgentResult(False, usage=budget.summary(), error=str(e),
                               message=f"**Agent failed:** {e}")
