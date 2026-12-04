"""
cli:  python -m agent "your task" [--docs ./lab_files] [--format zip|folder|md] [--ask]
      python -m agent "task" --base-url https://api.groq.com/openai/v1 --api-key KEY --model <name>
      python -m agent "task" --offline        # fake model, tests the pipeline instantly
"""

import argparse
import os

from . import Agent, Config, FakeLLM, OpenAICompatLLM
from .core import LLM
from .tools import Approve


def main(argv: list[str] | None = None) -> None:
    """parse args, build the Agent, print progress lines and the final message."""
    ap = argparse.ArgumentParser(prog="agent")
    ap.add_argument("task", nargs="?")
    ap.add_argument("--domain", help="profile name(s), e.g. digital-hardware or embedded-iot+software "
                                     "(default: auto-detect from the task)")
    ap.add_argument("--list-domains", action="store_true")
    ap.add_argument("--votes", type=int, help="grader votes per candidate (default 3)")
    ap.add_argument("--docs", help="folder of your own reference files for local rag")
    ap.add_argument("--format", help="zip, folder or md (default: zip; md in quick mode)")
    ap.add_argument("--mode", default="auto", choices=["auto", "full", "quick", "answer"],
                    help="auto (default) picks per task")
    ap.add_argument("--out", default="agent_output")
    ap.add_argument("--ask", action="store_true", help="confirm each download/install")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--base-url", help="any openai-compatible endpoint instead of ollama")
    ap.add_argument("--api-key", default=os.environ.get("AGENT_API_KEY", ""))
    ap.add_argument("--model", help="one model for every stage")
    ap.add_argument("--small-model", help="model for research/grading/review")
    a = ap.parse_args(argv)
    if a.list_domains:
        from .domains import load_profiles
        for n, p in sorted(load_profiles().items()):
            print(f"{n:20} {p.description}")
        return
    if not a.task:
        ap.error("a task is required")

    cfg = Config()
    if a.votes:
        cfg.grader_votes = a.votes
    if a.no_web:
        cfg.web_results = 0
    if a.model:
        cfg.design_model = cfg.worker_model = a.model
        cfg.research_model = cfg.grader_model = cfg.review_model = a.small_model or a.model
    elif a.small_model:
        cfg.research_model = cfg.grader_model = cfg.review_model = a.small_model

    llm: LLM | None = FakeLLM() if a.offline else (OpenAICompatLLM(a.base_url, a.api_key) if a.base_url else None)
    approve: Approve | None = (
        (lambda d: input(f"  allow: {d} ? [y/N] ").strip().lower() == "y") if a.ask else None)
    if a.offline:
        cfg.web_results = 0

    res = Agent(llm, cfg, approve).run(a.task, a.docs, a.format, a.out, domain=a.domain, mode=a.mode,
                                       on_event=lambda s, m: print(f"[{s}] {m}"))
    print("\n" + res.message)


if __name__ == "__main__":
    main()
