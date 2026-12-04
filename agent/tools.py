"""
tools.py - general tool configuration protocol. every tool, from a pip package to a
full fpga suite, is described by one ToolSpec and set up the same way:

    resolve -> check -> install (first method that works) -> configure env -> re-check

ToolSpec (json):
{
  "name": "oss-cad-suite",
  "provides": ["yosys", "iverilog", "vvp", "verilator"],   # executables it adds
  "check": "yosys -V",                                     # passes = already usable
  "install": [                                             # tried in order
    {"system": {"apt": "pkg", "brew": "pkg", "dnf": "pkg", "pacman": "pkg",
                "winget": "id", "choco": "pkg"}},
    {"pip": "package"},
    {"npm": "package"},
    {"github_release": "owner/repo", "asset": "regex with {os} {arch}"},
    {"archive": "https://... url with {os} {arch}"}
  ],
  "env": {"PATH": ["{root}/oss-cad-suite/bin"], "SOME_VAR": "{root}/x"},
  "post": ["xattr -dr com.apple.quarantine {root}"],       # registry specs only
  "platforms": {"darwin": {"post": [...]}}                 # per-os overrides
}

where specs come from:
  1. tool_registry.json next to this file (built-in recipes)
  2. $AGENT_TOOL_REGISTRY (your own recipes, same format, overrides built-ins)
  3. the design stage (llm-written specs for tools not in a registry) -> untrusted:
     downloads limited to trusted hosts, no post commands, every step goes through approve()
shorthand: "oss-cad-suite" (registry name), "pip:numpy", "npm:typescript", "sys:iverilog"

trust model (see docs/DESIGN.md): llm-written specs can't run "post" steps, can only
download from TRUSTED_HOSTS, and their "check"/"import" fields are restricted to a
version-style probe of a program they provide / a plain module name. verify commands
(run_verify) DO run model-written code from the candidate, unsandboxed beyond a temp
dir and a program allow-list: run the agent in a container or vm if that matters.

swap the whole thing by passing any object with an `ensure(items, approve, emit)`
method (the ToolInstaller protocol) to Agent(installer=...).

everything installs under ./.agent_tools/<name>/ and is recorded in manifest.json,
so later runs reuse it. nothing touches your global PATH.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .contracts import ToolItem, VerifyResult
from .core import Emit, noop_emit

# asked before every install/download, with a one-line description. return False to refuse.
Approve = Callable[[str], bool]
Spec = dict[str, Any]

TOOLS_DIR = Path(os.environ.get("AGENT_TOOLS_DIR", ".agent_tools")).resolve()
MANIFEST = TOOLS_DIR / "manifest.json"
BUILTIN_REGISTRY = Path(__file__).with_name("tool_registry.json")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-@/]{0,80}(\[[a-z0-9,_\-]+\])?([<>=!~]=?[0-9][0-9a-zA-Z.*]*)?$")
TRUSTED_HOSTS = ("github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com",
                 "api.github.com", "files.pythonhosted.org", "registry.npmjs.org")

# base programs verify commands may run; installed tools add their "provides"
RUN_ALLOW: set[str] = {"python", "python3", "pytest", "make", "cmake", "node", "npx", "tsc", "javac",
             "java", "go", "rustc", "cargo", "gcc", "g++", "clang", "clang++", "cc",
             "dotnet", "ruby", "lua", "sqlite3"}


# untrusted (llm-written) specs: what "import" and "check" may contain
MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
FLAG_RE = re.compile(r"^-{1,2}[A-Za-z][A-Za-z0-9_\-]*$")


def _approve_all(desc: str) -> bool:
    """default Approve: allow everything (the cli's --ask swaps in a y/N prompt)."""
    return True


# ---------------------------------------------------------------- platform

def plat() -> dict[str, str]:
    """current os/arch in the spellings release assets use: os, arch, arch_alt, os_alt."""
    s = platform.system().lower()
    os_ = {"darwin": "darwin", "windows": "windows"}.get(s, "linux")
    m = platform.machine().lower()
    arch = "arm64" if m in ("arm64", "aarch64") else "x64"
    return {"os": os_, "arch": arch, "arch_alt": "aarch64" if arch == "arm64" else "x86_64",
            "os_alt": {"windows": "win32", "darwin": "darwin", "linux": "linux"}[os_]}


def _fill(s: str, root: Path | None = None) -> str:
    p = plat()
    s = s.replace("{os}", p["os"]).replace("{arch}", p["arch"])
    s = s.replace("{arch_alt}", p["arch_alt"]).replace("{os_alt}", p["os_alt"])
    return s.replace("{root}", str(root)) if root else s


# ---------------------------------------------------------------- env

@dataclass
class ToolEnv:
    """environment additions from every configured tool; pass to subprocess runs."""
    path: list[str] = field(default_factory=list)
    vars: dict[str, str] = field(default_factory=dict)
    allowed: set[str] = field(default_factory=lambda: set(RUN_ALLOW))

    def merge(self, env: dict[str, Any], root: Path, provides: list[str]) -> None:
        """add a tool's env (PATH entries go first) and allow-list what it provides."""
        for k, v in (env or {}).items():
            vals = v if isinstance(v, list) else [v]
            filled = []
            for x in vals:
                x = _fill(str(x), root)
                filled += sorted(glob.glob(x)) if "*" in x else [str(Path(x).resolve())]
            vals = filled
            if k == "PATH":
                self.path = [x for x in vals if x not in self.path] + self.path
            else:
                self.vars[k] = os.pathsep.join(vals)
        self.allowed |= {Path(x).name for x in provides}

    def environ(self) -> dict[str, str]:
        e = {**os.environ, **self.vars}
        e["PATH"] = os.pathsep.join(self.path + [os.environ.get("PATH", "")])
        e["PYTHONPATH"] = os.pathsep.join([str(TOOLS_DIR / "_pip"), os.environ.get("PYTHONPATH", "")])
        return e

    def which(self, prog: str) -> str | None:
        return shutil.which(prog, path=self.environ()["PATH"])


# ---------------------------------------------------------------- registry + specs

def load_registry() -> dict[str, Spec]:
    """built-in recipes, then $AGENT_TOOL_REGISTRY on top. registry specs are trusted."""
    reg = {}
    for p in (BUILTIN_REGISTRY, os.environ.get("AGENT_TOOL_REGISTRY")):
        if p and Path(p).is_file():
            for spec in json.loads(Path(p).read_text()).get("tools", []):
                reg[spec["name"].lower()] = {**spec, "_trusted": True}
    return reg


def registry_names() -> list[str]:
    return sorted(load_registry())


def resolve(item: ToolItem, registry: dict[str, Spec]) -> Spec | None:
    """turn a shorthand string or llm-written dict into a full spec."""
    if isinstance(item, str):
        s = item.strip()
        if s.lower() in registry:
            return dict(registry[s.lower()])
        kind, _, val = s.partition(":")
        if val and kind in ("pip", "npm", "sys"):
            name = re.split(r"[\[<>=!~@]", val, maxsplit=1)[0] if kind != "npm" else val
            key = {"sys": "system"}.get(kind, kind)
            spec: Spec = {"name": f"{kind}-{name}", "install": [{key: val}],
                    "provides": [] if kind == "pip" else [name]}
            if kind == "sys":
                spec["install"] = [{"system": {m: val for m in ("apt", "brew", "dnf", "pacman", "choco")}}]
                spec["check"] = f"{val} --version"
            if kind == "pip":
                spec["import"] = name
            return spec
        return None
    if isinstance(item, dict) and item.get("name"):
        if str(item["name"]).lower() in registry:
            return dict(registry[str(item["name"]).lower()])
        spec = dict(item)
        spec["_trusted"] = False
        spec.pop("post", None)  # never run llm-written shell steps
        return spec
    return None


def _platform_spec(spec: Spec) -> Spec:
    over = (spec.get("platforms") or {}).get(plat()["os"], {})
    return {**spec, **over}


# ---------------------------------------------------------------- manifest

def _manifest() -> dict[str, Any]:
    try:
        m = json.loads(MANIFEST.read_text())
    except Exception:
        return {}
    return m if isinstance(m, dict) else {}


def _save_manifest(m: dict[str, Any]) -> None:
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2))


# ---------------------------------------------------------------- checks

def _run(argv: list[str], env: dict[str, str] | None = None, cwd: str | Path | None = None,
         timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)


def _untrusted_probe_ok(spec: Spec) -> bool:
    """an llm-written "check" may only be `<a program it provides> [--flags]`,
    e.g. "yosys -V", so a bad spec can't smuggle in an arbitrary command."""
    try:
        argv = shlex.split(_fill(str(spec.get("check", ""))))
    except ValueError:
        return False
    provides = {Path(p).name for p in spec.get("provides", []) or []}
    return bool(argv) and argv[0] in provides and all(FLAG_RE.match(a) for a in argv[1:])


def _check(spec: Spec, env: ToolEnv) -> bool:
    """is the tool usable right now? import probe, else check command, else all provides on PATH."""
    trusted = spec.get("_trusted", False)
    if spec.get("import") and (trusted or MODULE_RE.match(str(spec["import"]))):
        r = _run([sys.executable, "-c", f"import {spec['import'].replace('-', '_')}"], env.environ(), timeout=60)
        if r.returncode == 0:
            return True
    cmd = spec.get("check")
    if cmd and not trusted and not _untrusted_probe_ok(spec):
        cmd = None  # fall back to "are the provided programs on PATH"
    if not cmd and spec.get("provides"):
        return all(env.which(p) for p in spec["provides"])
    if not cmd:
        return False
    argv = shlex.split(_fill(cmd))
    exe = env.which(argv[0])
    if not exe:
        return False
    try:
        return _run([exe] + argv[1:], env.environ(), timeout=60).returncode == 0
    except Exception:
        return False


# ---------------------------------------------------------------- install methods

def _manager() -> str | None:
    s = plat()["os"]
    if s == "darwin":
        return "brew" if shutil.which("brew") else None
    if s == "windows":
        return "winget" if shutil.which("winget") else ("choco" if shutil.which("choco") else None)
    for exe, name in (("apt-get", "apt"), ("dnf", "dnf"), ("pacman", "pacman")):
        if shutil.which(exe):
            return name
    return None


def _sudo() -> list[str]:
    if os.name == "nt" or os.geteuid() == 0 or not shutil.which("sudo"):
        return []
    return ["sudo", "-n"]  # never hangs on a password prompt


def _system_cmd(mgr: str, pkg: str) -> list[str]:
    return {
        "apt": _sudo() + ["apt-get", "install", "-y", pkg],
        "dnf": _sudo() + ["dnf", "install", "-y", pkg],
        "pacman": _sudo() + ["pacman", "-S", "--noconfirm", pkg],
        "brew": ["brew", "install", pkg],
        "winget": ["winget", "install", "-e", "--id", pkg, "--accept-source-agreements",
                   "--accept-package-agreements"],
        "choco": ["choco", "install", "-y", pkg],
    }[mgr]


def _host_ok(url: str, trusted: bool) -> bool:
    m = re.match(r"^https://([^/]+)/", url)
    if not m:
        return False
    host = m.group(1).lower()
    return trusted or any(host == h or host.endswith("." + h) for h in TRUSTED_HOSTS)


def _download(url: str, dest: Path, emit: Emit) -> Path:
    headers: dict[str, str] = {"User-Agent": "free-agent"}
    if "api.github.com" in url and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if total and got - last > total / 10:
                last = got
                emit("tools", f"downloading {dest.name}: {100 * got // total}%")
    return dest


def _extract(archive: Path, root: Path) -> None:
    """unpack .tar*/.zip into root, refusing absolute or ".." member paths."""
    root.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith((".tgz", ".tar.gz", ".tar.xz", ".tar.bz2", ".tar")):
        with tarfile.open(archive) as t:
            if hasattr(tarfile, "data_filter"):
                t.extractall(root, filter="data")  # blocks path traversal + odd files
            else:
                for m in t.getmembers():
                    if m.name.startswith("/") or ".." in Path(m.name).parts:
                        raise ValueError(f"unsafe path in archive: {m.name}")
                t.extractall(root)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if n.startswith("/") or ".." in Path(n).parts:
                    raise ValueError(f"unsafe path in archive: {n}")
            z.extractall(root)
    else:
        raise ValueError(f"unsupported archive type: {archive.name} (installers like .exe need a manual run)")
    if os.name != "nt":  # restore exec bits zip can drop
        for p in root.rglob("bin/*"):
            if p.is_file():
                p.chmod(p.stat().st_mode | 0o111)


def _github_asset(repo: str, pattern: str | dict[str, str], emit: Emit) -> str:
    """download url of the latest release asset matching pattern (per-platform dict allowed)."""
    if isinstance(pattern, dict):  # per-platform patterns: {"linux-x64": "..."}
        p = plat()
        picked = pattern.get(f"{p['os']}-{p['arch']}") or pattern.get(p["os"])
        if not picked:
            raise ValueError("no release asset for this platform")
        pattern = picked
    rx = re.compile(_fill(pattern))
    tmp = Path(tempfile.mkdtemp()) / "rel.json"
    _download(f"https://api.github.com/repos/{repo}/releases/latest", tmp, noop_emit)
    rel = json.loads(tmp.read_text())
    for a in rel.get("assets", []):
        if rx.search(a["name"]):
            emit("tools", f"{repo} {rel.get('tag_name')}: {a['name']} ({a.get('size', 0) // 1_000_000} MB)")
            return str(a["browser_download_url"])
    raise ValueError(f"no asset in {repo} matching {rx.pattern}")


def _install_step(step: dict[str, Any], spec: Spec, root: Path, approve: Approve, emit: Emit) -> str:
    """run one install method; returns a short "how" label or raises with the reason."""
    trusted = spec.get("_trusted", False)
    tag = "" if trusted else " [llm-proposed spec]"

    if "pip" in step:
        pkg = str(step["pip"])
        if not NAME_RE.match(pkg):
            raise ValueError("invalid pip name")
        if not approve(f"pip install {pkg} -> {TOOLS_DIR / '_pip'}{tag}"):
            raise PermissionError("not approved")
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--target", str(TOOLS_DIR / "_pip"), pkg]
        r = _run(cmd)
        if r.returncode and "externally-managed" in r.stderr:
            r = _run(cmd + ["--break-system-packages"])
        if r.returncode:
            raise RuntimeError(r.stderr.strip()[-300:])
        if str(TOOLS_DIR / "_pip") not in sys.path:
            sys.path.insert(0, str(TOOLS_DIR / "_pip"))
        return f"pip {pkg}"

    if "npm" in step:
        pkg = str(step["npm"])
        if not NAME_RE.match(pkg) or not shutil.which("npm"):
            raise ValueError("npm missing or invalid package")
        if not approve(f"npm install {pkg} -> {root}{tag}"):
            raise PermissionError("not approved")
        r = _run(["npm", "install", "--prefix", str(root), pkg])
        if r.returncode:
            raise RuntimeError(r.stderr.strip()[-300:])
        spec.setdefault("env", {}).setdefault("PATH", []).append("{root}/node_modules/.bin")
        return f"npm {pkg}"

    if "system" in step:
        mgr = _manager()
        found = (step["system"] or {}).get(mgr) if mgr else None
        if not mgr or not found:
            raise ValueError(f"no system package for manager {mgr}")
        pkg = str(found)
        if not NAME_RE.match(pkg):
            raise ValueError("invalid package name")
        cmd = _system_cmd(mgr, pkg)
        if not approve(" ".join(cmd) + tag):
            raise PermissionError(f"not approved (manual: {' '.join(cmd)})")
        r = _run(cmd)
        if r.returncode and mgr == "apt":  # fresh machines often need an index refresh
            _run(_sudo() + ["apt-get", "update"])
            r = _run(cmd)
        if r.returncode and mgr == "brew":
            alt = {"iverilog": "icarus-verilog"}.get(pkg)
            if alt:
                r = _run(_system_cmd(mgr, alt))
        if r.returncode:
            raise RuntimeError(f"failed, run manually: {' '.join(cmd)}")
        return f"{mgr} {pkg}"

    if "github_release" in step or "archive" in step:
        if "github_release" in step:
            url = _github_asset(step["github_release"], step.get("asset", ""), emit)
        else:
            url = _fill(step["archive"])
        if not _host_ok(url, trusted):
            raise PermissionError(f"untrusted download host: {url}")
        if not approve(f"download + extract {url} -> {root}{tag}"):
            raise PermissionError("not approved")
        with tempfile.TemporaryDirectory() as d:
            arc = _download(url, Path(d) / url.rsplit("/", 1)[-1].split("?")[0], emit)
            _extract(arc, root)
        return f"archive {url.rsplit('/', 1)[-1]}"

    raise ValueError(f"unknown install method: {list(step)}")


# ---------------------------------------------------------------- public entry

def ensure_tools(items: list[ToolItem], approve: Approve = _approve_all,
                 emit: Emit = noop_emit) -> tuple[ToolEnv, dict[str, str]]:
    """resolve -> check -> install -> configure -> re-check, for every requested tool.

    returns (env for subprocess runs, {tool name: status}). status starts with "ok",
    "installed via ..." or "failed: ..."; the plan tells the generator not to depend on
    failed tools. tools from earlier runs (manifest.json) are always on the env."""
    registry = load_registry()
    manifest = _manifest()
    env = ToolEnv()
    status: dict[str, str] = {}

    # reuse everything installed by earlier runs
    for m in manifest.values():
        env.merge(m.get("env", {}), Path(m["root"]), m.get("provides", []))

    for item in items:
        spec = resolve(item, registry)
        label = item if isinstance(item, str) else str(item.get("name", item))
        if not spec:
            status[label] = "failed: unknown tool and no spec"
            continue
        spec = _platform_spec(spec)
        name = re.sub(r"[^a-z0-9._-]", "_", spec["name"].lower())
        root = TOOLS_DIR / name
        env.merge(spec.get("env", {}), root, spec.get("provides", []))

        if _check(spec, env):
            status[name] = "ok"
            continue

        errors: list[str] = []
        for step in spec.get("install", []):
            try:
                how = _install_step(step, spec, root, approve, emit)
            except Exception as e:
                errors.append(f"{list(step)[0]}: {e}")
                continue
            env.merge(spec.get("env", {}), root, spec.get("provides", []))
            for cmd in spec.get("post", []) if spec.get("_trusted") else []:
                argv = shlex.split(_fill(cmd, root))
                exe = env.which(argv[0])
                if exe:
                    _run([exe] + argv[1:], env.environ(), cwd=root, timeout=300)
            if _check(spec, env):
                status[name] = f"installed via {how}"
                manifest[name] = {"root": str(root), "env": spec.get("env", {}),
                                  "provides": spec.get("provides", [])}
                _save_manifest(manifest)
                break
            errors.append(f"{how}: installed but check failed")
        else:
            status[name] = "failed: " + ("; ".join(errors) or "no install methods")
        emit("tools", f"{name}: {status[name]}")
    return env, status


def ensure_models(models: list[str], host: str = "http://localhost:11434",
                  approve: Approve = _approve_all, emit: Emit = noop_emit) -> dict[str, str]:
    """pull any missing ollama models (free, one-time download). {model: "ok"|"installed"|"failed: ..."}."""
    status: dict[str, str] = {}
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as r:
            have = {m["name"] for m in json.loads(r.read()).get("models", [])}
    except Exception as e:
        return {m: f"failed: ollama not reachable at {host} ({e})" for m in models}
    for m in dict.fromkeys(models):
        if m in have or f"{m}:latest" in have:
            status[m] = "ok"
            continue
        if not approve(f"ollama pull {m}"):
            status[m] = "failed: not approved"
            continue
        emit("tools", f"pulling {m} (first time only)")
        req = urllib.request.Request(f"{host}/api/pull", data=json.dumps({"model": m, "stream": False}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                status[m] = "installed" if json.loads(r.read()).get("status") == "success" else "failed"
        except Exception as e:
            status[m] = f"failed: {e}"
    return status


# ---------------------------------------------------------------- verification runs

def run_verify(files: dict[str, str], commands: list[str], env: ToolEnv | None = None,
               timeout: int = 120) -> list[VerifyResult]:
    """write candidate to a temp dir and run each command there. no shell, allow-listed programs.
    a program that isn't installed is reported with missing=True and doesn't count as a fail."""
    env = env or ToolEnv()
    results: list[VerifyResult] = []
    if not commands:
        return results
    with tempfile.TemporaryDirectory(prefix="agent_verify_") as d:
        for path, body in files.items():
            p = Path(d, path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body)
        for cmd in commands[:6]:
            try:
                argv = shlex.split(cmd)
            except ValueError as e:
                results.append({"cmd": cmd, "ok": False, "out": f"bad command: {e}"})
                continue
            if not argv:
                continue
            prog = Path(argv[0]).name
            if prog not in env.allowed:
                results.append({"cmd": cmd, "ok": False, "out": f"'{prog}' not allowed"})
                continue
            exe = sys.executable if prog in ("python", "python3") else env.which(argv[0])
            if not exe:
                results.append({"cmd": cmd, "ok": False, "out": f"'{prog}' not installed", "missing": True})
                continue
            try:
                r = _run([exe] + argv[1:], env.environ(), cwd=d, timeout=timeout)
                results.append({"cmd": cmd, "ok": r.returncode == 0,
                                "out": (r.stdout + r.stderr).strip()[-1500:]})
            except subprocess.TimeoutExpired:
                results.append({"cmd": cmd, "ok": False, "out": f"timed out after {timeout}s"})
    return results


def verify_text(results: list[VerifyResult]) -> str:
    if not results:
        return "no verify commands"
    return "\n".join(f"$ {r['cmd']} -> {'PASS' if r['ok'] else 'FAIL'}\n{r['out'][-600:]}" for r in results)


# ---------------------------------------------------------------- the installer seam

class ToolInstaller(Protocol):
    """anything that can make tools available and say how to run them.
    swap in a container-backed or no-op installer via Agent(installer=...)."""

    def ensure(self, items: list[ToolItem], approve: Approve = _approve_all,
               emit: Emit = noop_emit) -> tuple[ToolEnv, dict[str, str]]: ...


class LocalToolInstaller:
    """default: installs under ./.agent_tools with ensure_tools()."""

    def ensure(self, items: list[ToolItem], approve: Approve = _approve_all,
               emit: Emit = noop_emit) -> tuple[ToolEnv, dict[str, str]]:
        return ensure_tools(items, approve, emit)
