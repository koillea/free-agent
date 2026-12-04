"""free-agent: a free, stdlib-only research -> generate -> finalize agent. see pipeline.py."""

from .contracts import RubricItem, RubricRow, Source, VerifyResult
from .core import LLM, Config, FakeLLM, OllamaLLM, OpenAICompatLLM
from .domains import DomainProfile, detect_domain, load_profiles
from .pipeline import Agent, AgentResult
from .research import DefaultWebSearcher, WebSearcher
from .tools import LocalToolInstaller, ToolInstaller

__all__ = ["Agent", "AgentResult", "Config", "LLM", "OllamaLLM", "OpenAICompatLLM", "FakeLLM",
           "DomainProfile", "detect_domain", "load_profiles",
           "WebSearcher", "DefaultWebSearcher", "ToolInstaller", "LocalToolInstaller",
           "RubricItem", "RubricRow", "Source", "VerifyResult"]
