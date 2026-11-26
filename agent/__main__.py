"""
cli:  python -m agent "your task" [--docs ./lab_files] [--format zip|folder|md] [--ask]
      python -m agent "task" --base-url https://api.groq.com/openai/v1 --api-key KEY --model <name>
      python -m agent "task" --offline        # fake model, tests the pipeline instantly
"""

import argparse
import os

from . import Agent, Config, FakeLLM, OpenAICompatLLM


def main():
    ap = argparse.ArgumentParser(prog="agent")
    ap.add_argument("task")
    ap.add_argument("--docs", help="folder of your own reference files for local rag")
    ap.add_argument("--format", default="zip", help="zip (default), folder, md")
    ap.add_argument("--out", default="agent_output")
    ap.add_argument("--ask", action="store_true", help="confirm each download/install")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--base-url", help="any openai-compatible endpoint instead of ollama")
    ap.add_argument("--api-key", default=os.environ.get("AGENT_API_KEY", ""))
    ap.add_argument("--model", help="one model for every stage")
    ap.add_argument("--small-model", help="model for research/grading/review")
    a = ap.parse_args()

    cfg = Config()
    if a.no_web:
        cfg.web_results = 0
    if a.model:
        cfg.design_model = cfg.worker_model = a.model
        cfg.research_model = cfg.grader_model = cfg.review_model = a.small_model or a.model
    elif a.small_model:
        cfg.research_model = cfg.grader_model = cfg.review_model = a.small_model

    llm = FakeLLM() if a.offline else (OpenAICompatLLM(a.base_url, a.api_key) if a.base_url else None)
    approve = (lambda d: input(f"  allow: {d} ? [y/N] ").strip().lower() == "y") if a.ask else None
    if a.offline:
        cfg.web_results = 0

    res = Agent(llm, cfg, approve).run(a.task, a.docs, a.format, a.out,
                                       on_event=lambda s, m: print(f"[{s}] {m}"))
    print("\n" + res.message)


if __name__ == "__main__":
    main()
