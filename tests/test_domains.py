"""Tests for agent.domains: profile loading, detection, merging and config."""
from __future__ import annotations

import json

import pytest

from agent.core import Config
from agent.domains import (
    DomainProfile,
    apply_config,
    detect_domain,
    load_profiles,
    merge,
    resolve_domain,
)


def test_builtin_profiles_load_and_include_general() -> None:
    profiles = load_profiles()
    assert "general" in profiles
    assert len(profiles) > 1


def test_from_dict_ignores_unknown_keys() -> None:
    p = DomainProfile.from_dict({"name": "x", "bogus": 1, "rules": ["r"]})
    assert p.name == "x" and p.rules == ["r"]
    assert not hasattr(p, "bogus")


def test_block_renders_only_requested_parts() -> None:
    p = DomainProfile(name="hw", rules=["use clk"], units=["ns"], style=["lowercase"])
    text = p.block("rules", "units")
    assert "use clk" in text and "ns" in text
    assert "lowercase" not in text  # style not requested


def test_block_empty_when_nothing_applies() -> None:
    assert DomainProfile(name="bare").block("rules", "style") == ""


def test_merge_joins_lists_without_duplicates() -> None:
    a = DomainProfile(name="a", rules=["x", "y"], keywords=["k"])
    b = DomainProfile(name="b", rules=["y", "z"], keywords=["k"])
    m = merge([a, b])
    assert m.name == "a+b"
    assert m.rules == ["x", "y", "z"]
    assert m.keywords == ["k"]


def test_merge_takes_strictest_numeric_config() -> None:
    a = DomainProfile(name="a", config={"target_score": 90})
    b = DomainProfile(name="b", config={"target_score": 95})
    assert merge([a, b]).config["target_score"] == 95


def test_merge_single_profile_is_identity() -> None:
    a = DomainProfile(name="a", rules=["x"])
    assert merge([a]) is a


def test_detect_domain_uses_keywords() -> None:
    profiles = {
        "general": DomainProfile(name="general"),
        "hw": DomainProfile(name="hw", keywords=["verilog", "fpga", "alu"]),
    }
    picked = detect_domain("write a verilog alu for an fpga", profiles)
    assert "hw" in picked.name


def test_detect_domain_falls_back_to_general() -> None:
    profiles = {
        "general": DomainProfile(name="general"),
        "hw": DomainProfile(name="hw", keywords=["verilog"]),
    }
    assert detect_domain("write a poem about spring", profiles).name == "general"


def test_resolve_domain_explicit_name() -> None:
    assert resolve_domain("general", "anything").name == "general"


def test_resolve_domain_unknown_raises() -> None:
    with pytest.raises(ValueError):
        resolve_domain("nonexistent-domain", "task")


def test_resolve_domain_combination() -> None:
    names = sorted(n for n in load_profiles() if n != "general")
    if len(names) >= 2:
        combo = f"{names[0]}+{names[1]}"
        assert resolve_domain(combo, "task").name == combo


def test_apply_config_overrides_and_reports() -> None:
    cfg = Config()
    profile = DomainProfile(name="safety", config={"target_score": 99.0})
    changed = apply_config(profile, cfg)
    assert cfg.target_score == 99.0
    assert any("target_score" in c for c in changed)


def test_external_profiles_env(monkeypatch, tmp_path) -> None:
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"profiles": [{"name": "mycustom", "keywords": ["xyz"]}]}))
    monkeypatch.setenv("AGENT_DOMAIN_PROFILES", str(extra))
    profiles = load_profiles()
    assert "mycustom" in profiles


# ---------------------------------------------------------------- detection on the built-in profiles

@pytest.mark.parametrize("task,expected", [
    ("write a verilog alu with a testbench", "digital-hardware"),
    ("arduino sketch that reads a temperature sensor", "embedded-iot"),
    ("size the resistor for an led circuit", "electrical-circuits"),
    ("write a cover letter", "general"),
    ("what is 20% of 80", "general"),
])
def test_builtin_detection(task: str, expected: str) -> None:
    assert detect_domain(task).name.split("+")[0] == expected


def test_detection_is_whole_word() -> None:
    # "rtl" must not fire inside "shirtless", "aci" not inside "racism"
    assert detect_domain("a shirtless, gracious and tacit poem").name == "general"


def test_close_second_domain_is_merged() -> None:
    p = detect_domain("arduino firmware for an esp32 sensor written in c++ with python tooling")
    assert set(p.name.split("+")) == {"embedded-iot", "software"}


def test_weak_second_domain_is_not_merged() -> None:
    p = detect_domain("arduino esp32 firmware sensor in python")
    assert p.name == "embedded-iot"


def test_safety_critical_profiles_raise_the_bar() -> None:
    for name in ("civil-structural", "mechanical"):
        cfg = Config()
        apply_config(resolve_domain(name, ""), cfg)
        assert cfg.target_score == 90 and cfg.grader_votes == 5


def test_every_builtin_profile_is_well_formed() -> None:
    cfg_fields = set(Config.__dataclass_fields__)
    for name, p in load_profiles().items():
        assert name == p.name.lower()
        assert set(p.config) <= cfg_fields, name               # typo'd overrides would be ignored
        for r in p.rubric:
            assert r["criterion"] and float(r["weight"]) > 0, name
        if name != "general":
            assert p.keywords, name
