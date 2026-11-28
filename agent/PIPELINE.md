# Free General-Task Agent: Pipeline

Free to run: local models through Ollama (or any free OpenAI-compatible endpoint), free web search, free tool downloads. The core needs only the Python standard library.

```
task (+ optional docs folder, chat context, output format, domain, mode)
 │
 ▼  MODE  modes.py  ─ answer: 1 call, reply in chat, stop here
 │                    quick: no web, 1 vote, ≤2 candidates, md output
 │                    full: everything below (always for engineering domains)
 │
 ▼  STAGE 0  domains.py  ─ pick a domain profile from task keywords (free) or --domain;
 │                          its rules, rubric, style, tools, units and config overrides
 │                          are read by every stage below
 │
 ▼  STAGE 1  research.py  ─ plan only, no deliverable is written
 │   1. local RAG     BM25 over your docs (lab handouts, specs, code)        free
 │   2. web RAG       small model writes queries → ddgs search
 │                    (fallback: Wikipedia + arXiv) → fetch pages → BM25
 │                    keeps the relevant chunks → small model writes
 │                    paraphrased notes tagged [n] to sources
 │   3. design        bigger model → problem, steps, risks, deliverables,
 │                    tools, verify commands, weighted rubric (fixed from here on)
 │   4. tools         tools.py sets up every tool the plan names
 │
 ▼  STAGE 2  generate.py
 │   loop:
 │     candidate  = worker model implements design (revisions send only changed files)
 │     checks     = syntax checks + verify commands run in a temp sandbox    free
 │     score      = majority-vote rubric score − 5 per failed check (max −40)
│                  (N grader votes, varied role/rubric order/temperature;
│                   median per criterion; skip vote 3 if votes 1+2 agree)
 │     if score ≥ best + min_gain → keep (new best)
 │          if best ≥ target_score → STOP (up to standard)
 │     else → trash it, redesign the steps (rubric unchanged)
 │          if `patience` trashes in a row → EARLY STOP (saves time/tokens)
 │     token or runtime budget hit (minus finalize reserve) → EARLY STOP
 │
 ▼  STAGE 3  finalize.py
     1. syntax checks + verify runs again                                     free
     2. reviewer (small model): bugs, typos, syntax, misinformation,
        broken references → small find/replace edits, not rewrites
     3. errors remain? one targeted fix pass, kept only if errors go down
     4. package: zip (default) | folder | md, plus REPORT.md
        (plan, redesigns, rubric scores, candidate history, tool status,
         final checks, known issues, research notes, sources)
```

## Files

| File | Role |
|---|---|
| `pipeline.py` | `Agent.run()`, the only thing a UI calls |
| `modes.py` | Picks answer / quick / full per task |
| `research.py` | Stage 1: RAG, design, rubric, tool list |
| `generate.py` | Stage 2: candidates, scoring, trash/redesign, stopping |
| `finalize.py` | Stage 3: second screening and packaging |
| `tools.py` | General tool configuration protocol, sandboxed verify runs |
| `domains.py` / `domain_profiles.json` | Domain profiles: field rules, forced rubric criteria, config overrides |
| `tool_registry.json` | Built-in tool recipes (OSS CAD Suite, iverilog, RISC-V gcc, ...) |
| `core.py` | Config, token budget, free LLM adapters, parsing, static checks |

## Setup (one time)

```bash
# install ollama from ollama.com, then:
ollama pull qwen3:4b && ollama pull qwen3:8b   # the agent also pulls missing models itself
python -m agent "your task"                       # run from the folder that contains agent/
python -m agent "test" --offline                  # no model needed, checks the wiring
```

Other free backends: `--base-url http://localhost:1234/v1` (LM Studio / llama.cpp server), or a free hosted tier with `--base-url ... --api-key ... --model ...`.

## Chat UI integration

```python
from agent import Agent, Config

agent = Agent(config=Config(), approve=lambda desc: ui.confirm(desc))  # approve is optional
res = agent.run(user_message,
                docs_dir=uploads_folder,          # optional local RAG
                output_format="zip",              # zip | folder | md
                context=chat_summary,             # optional prior chat
                on_event=lambda stage, msg: ui.status(f"{stage}: {msg}"))
ui.reply(res.message)            # ready-made markdown
ui.attach(res.package_path)
res.to_dict()                    # json for web backends
```

Works the same in Streamlit, Gradio, FastAPI, Discord/Slack bots or a terminal. The agent has no UI code; it only uses `on_event` for progress, `approve` for installs, and returns `AgentResult`.

## Tool configuration protocol

Every tool is one **ToolSpec**, processed the same way:
**resolve → check → install (first method that works) → configure env → re-check → record in manifest**

```json
{
  "name": "oss-cad-suite",
  "provides": ["yosys", "iverilog", "vvp", "verilator"],
  "check": "yosys -V",
  "install": [
    {"system": {"apt": "...", "brew": "...", "dnf": "...", "pacman": "...", "winget": "...", "choco": "..."}},
    {"pip": "package"},
    {"npm": "package"},
    {"github_release": "owner/repo", "asset": "regex with {os} {arch}  (or a per-platform dict)"},
    {"archive": "https://... {os} {arch}"}
  ],
  "env": {"PATH": ["{root}/oss-cad-suite/bin"], "VAR": "{root}/x"},
  "post": ["xattr -dr com.apple.quarantine {root}"],
  "platforms": {"darwin": {"post": ["..."]}, "windows": {"env": {"PATH": ["..."]}}}
}
```

- **Placeholders:** `{os}` linux/darwin/windows, `{os_alt}` linux/darwin/win32, `{arch}` x64/arm64, `{arch_alt}` x86_64/aarch64, `{root}` install dir. Env paths can use `*` globs.
- **Where specs come from:** `tool_registry.json`, then your own file at `$AGENT_TOOL_REGISTRY` (overrides), then specs the design stage writes for tools it doesn't know.
- **Shorthand** the designer can use: `"oss-cad-suite"`, `"pip:numpy"`, `"npm:typescript"`, `"sys:ngspice"`.
- **Isolation:** everything installs into `./.agent_tools/` (pip goes to `_pip/`). Your global PATH is never changed. `manifest.json` lets later runs reuse installs.
- **Adding a toolchain:** add one JSON entry to your registry file, no code changes. For example, a lab's custom simulator from a GitHub release.

## Safety

- LLM-written specs can only download from GitHub/PyPI/npm hosts, and their `post` commands are removed.
- Every install goes through `approve(description)`. The default approves everything; `--ask` or a UI callback lets you confirm each one.
- System installs use `sudo -n`, so they never hang on a password; if that fails, the report gives the exact command to run.
- Archives are checked for path traversal. Verify commands run in a temp folder with a timeout and no shell, and only programs on the allowlist or provided by an installed tool can run.

## Settings that control speed and resource use (`Config`)

| Setting | Default | Effect |
|---|---|---|
| `research_model` / `grader_model` / `review_model` | `qwen3:4b` | Small model for reading and judging |
| `design_model` / `worker_model` | `qwen3:8b` | Bigger model only where quality is made |
| `think` | `False` | Qwen3 thinking mode off (big time/token saver) |
| `target_score` | 85 | "Up to standard" stop line |
| `min_gain` | 2 | A candidate must beat the best by this much to be kept |
| `patience` | 2 | Trashed candidates in a row before early stop |
| `grader_votes` / `vote_agree` | 3 / 5 | Majority-vote grading; skip remaining votes when the first two agree |
| `max_candidates` | 5 | Hard cap on candidates |
| `max_total_tokens` / `max_runtime_s` | 250k / 1800 s | Budget; `finalize_reserve` keeps 15% for stage 3 |
| `web_results` / `fetch_pages` | 5 / 3 | Research breadth (0 = offline) |
| `num_ctx` | 16384 | Context window per call; raise for big codebases if you have the RAM |

Why it stays cheap: free checks run before the grader; revisions send only changed files; reviews return edits instead of rewrites; system prompts stay fixed between candidates so Ollama reuses its prompt cache; BM25 cuts web pages down to the relevant chunks before any model reads them.
