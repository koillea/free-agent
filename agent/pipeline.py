"""
pipeline.py - the one entry point a chat ui needs.

    from agent import Agent
    agent = Agent()                                    # free local models via ollama
    res = agent.run("write a 4-bit alu in verilog with a testbench, simulate with oss cad suite",
                    on_event=lambda stage, msg: ui.status(stage, msg))
    ui.reply(res.message)                              # markdown summary for the chat
    ui.attach(res.package_path)                        # zip / folder / md

stages: research (plan + rubric + tools) -> generate (candidates vs rubric) -> finalize (screen + package)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .core import LLM, Budget, Config, Emit, OllamaLLM, noop_emit
from .finalize import run_finalize
from .generate import run_generate
from .research import run_research
from .tools import Approve, _approve_all, ensure_models


@dataclass
class AgentResult:
    ok: bool
    package_path: str = ""
    score: float = 0.0
    stop_reason: str = ""
    files: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    error: str = ""
    message: str = ""        # ready-to-post markdown for any chat ui

    def to_dict(self) -> dict:
        return asdict(self)


class Agent:
    def __init__(self, llm: LLM | None = None, config: Config | None = None,
                 approve: Approve | None = None, ollama_host: str = "http://localhost:11434"):
        self.cfg = config or Config()
        self.llm = llm or OllamaLLM(ollama_host, self.cfg)
        self.approve = approve or _approve_all     # swap for a ui confirm dialog
        self.ollama_host = ollama_host

    def run(self, task: str, docs_dir: str | None = None, output_format: str = "zip",
            out_dir: str = "agent_output", context: str = "",
            on_event: Emit | None = None) -> AgentResult:
        emit = on_event or noop_emit
        budget = Budget(self.cfg)
        try:
            if isinstance(self.llm, OllamaLLM):
                models = [self.cfg.research_model, self.cfg.design_model, self.cfg.worker_model,
                          self.cfg.grader_model, self.cfg.review_model]
                st = ensure_models(models, self.ollama_host, self.approve, emit)
                bad = {m: s for m, s in st.items() if s.startswith("failed")}
                if bad:
                    raise RuntimeError(f"models unavailable: {bad}")

            emit("stage", "1/3 research + design")
            design = run_research(task, self.llm, self.cfg, budget, docs_dir, context, emit, self.approve)

            emit("stage", "2/3 generate")
            gen = run_generate(design, self.llm, self.cfg, budget, emit)

            emit("stage", "3/3 finalize")
            path, files = run_finalize(gen, self.llm, self.cfg, budget, output_format, out_dir, emit)

            score = gen.best.score if gen.best else 0.0
            msg = (f"**Done** - score {score:.0f}/100 ({gen.stop_reason}).\n\n"
                   f"Files: {', '.join(files) or 'none'}\n\n"
                   f"Package: `{path}` (includes REPORT.md with plan, rubric, checks and sources)\n\n"
                   f"Usage: {budget.summary()['tokens']:,} tokens, {budget.summary()['seconds']}s")
            return AgentResult(bool(files), path, score, gen.stop_reason, list(files),
                               budget.summary(), message=msg)
        except Exception as e:
            emit("error", str(e))
            return AgentResult(False, usage=budget.summary(), error=str(e),
                               message=f"**Agent failed:** {e}")
