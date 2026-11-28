"""
domains.py - domain profiles: field-specific rules every stage reads.

a profile says what "good" means in one field (digital hardware, circuits, civil, ...):
  rules         must-follow requirements (generator, grader and reviewer all see them)
  rubric        criteria forced into the rubric, so the grader always checks them
  style         conventions for the generator
  tools         default tools for the designer (same names/shorthand as tools.py)
  verify_hints  example check commands for the designer
  units         units the reviewer checks
  search_hints  what kind of sources research should look for
  config        Config overrides (e.g. stricter target_score for safety-critical fields)

pick one by name (domain="digital-hardware"), combine with "+" ("embedded-iot+software"),
or leave it out and detect_domain() picks from the task's keywords (free, no llm call).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

BUILTIN = Path(__file__).with_name("domain_profiles.json")


@dataclass
class DomainProfile:
    name: str = "general"
    description: str = ""
    keywords: list = field(default_factory=list)
    rules: list = field(default_factory=list)
    rubric: list = field(default_factory=list)
    style: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    verify_hints: list = field(default_factory=list)
    units: list = field(default_factory=list)
    search_hints: list = field(default_factory=list)
    config: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "DomainProfile":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def block(self, *parts: str) -> str:
        """prompt text for the parts a stage needs; empty if nothing applies."""
        out = []
        if "rules" in parts and self.rules:
            out.append("DOMAIN RULES (" + self.name + "):\n" + "\n".join(f"- {r}" for r in self.rules))
        if "style" in parts and self.style:
            out.append("DOMAIN STYLE:\n" + "\n".join(f"- {s}" for s in self.style))
        if "units" in parts and self.units:
            out.append("UNITS TO CHECK: " + ", ".join(self.units))
        if "tools" in parts and (self.tools or self.verify_hints):
            out.append(f"SUGGESTED TOOLS: {self.tools}\nEXAMPLE VERIFY COMMANDS: {self.verify_hints}")
        if "search" in parts and self.search_hints:
            out.append("PREFER SOURCES: " + "; ".join(self.search_hints))
        return "\n\n".join(out)


def load_profiles() -> dict[str, DomainProfile]:
    profiles = {}
    for p in (BUILTIN, os.environ.get("AGENT_DOMAIN_PROFILES")):
        if p and Path(p).is_file():
            for d in json.loads(Path(p).read_text(encoding="utf-8")).get("profiles", []):
                profiles[d["name"].lower()] = DomainProfile.from_dict(d)
    profiles.setdefault("general", DomainProfile())
    return profiles


def merge(profiles: list[DomainProfile]) -> DomainProfile:
    """combine profiles: lists are joined without duplicates, strictest config wins."""
    if len(profiles) == 1:
        return profiles[0]

    def join(attr):
        seen, out = set(), []
        for p in profiles:
            for x in getattr(p, attr):
                key = json.dumps(x, sort_keys=True) if isinstance(x, dict) else x
                if key not in seen:
                    seen.add(key)
                    out.append(x)
        return out

    config = {}
    for p in profiles:
        for k, v in p.config.items():
            config[k] = max(config.get(k, v), v) if isinstance(v, (int, float)) else v
    return DomainProfile(
        name="+".join(p.name for p in profiles),
        description="; ".join(p.description for p in profiles if p.description),
        **{a: join(a) for a in ("keywords", "rules", "rubric", "style", "tools",
                                "verify_hints", "units", "search_hints")},
        config=config,
    )


def _hits(task: str, keywords: list[str]) -> int:
    t = task.lower()
    return sum(1 for k in keywords if re.search(r"(?<![a-z0-9])" + re.escape(k.lower()) + r"(?![a-z0-9])", t))


def detect_domain(task: str, profiles: dict[str, DomainProfile] | None = None) -> DomainProfile:
    """keyword scoring. takes the best match, plus a close second (e.g. iot + software)."""
    profiles = profiles or load_profiles()
    scored = sorted(((_hits(task, p.keywords), p) for n, p in profiles.items() if n != "general"),
                    key=lambda x: -x[0])
    if not scored or scored[0][0] == 0:
        return profiles["general"]
    picked = [scored[0][1]]
    if len(scored) > 1 and scored[1][0] >= 2 and scored[1][0] >= scored[0][0] / 2:
        picked.append(scored[1][1])
    return merge(picked)


def resolve_domain(domain: str | None, task: str) -> DomainProfile:
    profiles = load_profiles()
    if not domain:
        return detect_domain(task, profiles)
    names = [n.strip().lower() for n in domain.split("+") if n.strip()]
    missing = [n for n in names if n not in profiles]
    if missing:
        raise ValueError(f"unknown domain {missing}; available: {sorted(profiles)}")
    return merge([profiles[n] for n in names])


def apply_config(profile: DomainProfile, cfg) -> list[str]:
    """apply a profile's Config overrides; returns what changed."""
    changed = []
    for k, v in profile.config.items():
        if hasattr(cfg, k) and getattr(cfg, k) != v:
            changed.append(f"{k}: {getattr(cfg, k)} -> {v}")
            setattr(cfg, k, v)
    return changed
