"""Autonomous local project generation: plan, write under Projects/, run, fix, open in VS Code."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import brain
import memory

PROJECTS_ROOT = Path(__file__).resolve().parent / "Projects"
MAX_FIX_ATTEMPTS = int(os.environ.get("BLUE_CODER_MAX_FIXES", "5"))
RUN_TIMEOUT = int(os.environ.get("BLUE_CODER_RUN_TIMEOUT", "90"))

PLANNER_SYSTEM = """You are a software architect. The user will describe a small project to build locally.

Output **only** valid JSON (no markdown fences, no commentary) with this shape:
{
  "project_name": "PascalCaseShortName",
  "kind": "python_cli" | "python_script" | "static_web",
  "summary": "one sentence",
  "run_command": ["python", "main.py"],
  "files": [
    {"path": "relative/path.ext", "purpose": "what this file does"}
  ]
}

Rules:
- project_name: alphanumeric only, brief (e.g. SimpleCalc, LandingPage).
- List **every** file you will create before any code exists; use forward slashes in path.
- kind=python_cli: console Python; must run non-interactively for automated test (use argparse with an example invocation, or a `demo()` that runs if no args, and exits with code 0).
- kind=static_web: index.html plus optional css/js; run_command must be ["python", "-c", "<one-liner that validates index.html exists and prints OK>"] — use a tiny inline Python assert, no server required.
- kind=python_script: single or few scripts; same non-interactive rule as python_cli.
- Do not include paths outside the project (no ..).
- Keep scope small: typically 1-6 files.
"""

CODER_SYSTEM = """You are an expert programmer. Implement the project per the JSON plan.

Output **only** file blocks in this exact format (repeat for each file):

===FILE: relative/path/to/file===
<file content here, raw, no markdown code fences around the whole file>
===ENDFILE===

Requirements:
- Complete, runnable code; sensible comments at file top and non-obvious logic.
- UTF-8 text; use LF newlines inside file bodies.
- For Python: compatible with Python 3.10+; no exotic third-party libs unless stdlib.
- For HTML/CSS: semantic, accessible basics; link assets with relative paths.
- Do not include BLUE_ACTION or other noise outside FILE blocks.
"""


@dataclass
class PendingBuild:
    description: str
    plan: dict[str, Any]
    formatted_plan: str


_pending: PendingBuild | None = None


def projects_root() -> Path:
    return PROJECTS_ROOT


def get_pending() -> PendingBuild | None:
    return _pending


def cancel_pending() -> None:
    global _pending
    _pending = None


def _slug_project_name(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "", name.strip())
    if not s:
        return "BlueProject"
    return s[:48]


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object in model output, sir.")
    return json.loads(text[start : end + 1])


def _chat_coder(messages: list[dict[str, str]], model: str) -> str:
    data = brain.chat(messages, model=model)
    return (data.get("message") or {}).get("content") or ""


def _normalize_plan(plan: dict[str, Any]) -> None:
    """Ensure run_command is usable on Windows (sys.executable substitution happens later)."""
    k = str(plan.get("kind", ""))
    rc = plan.get("run_command")
    if not rc or not isinstance(rc, list):
        if k == "static_web":
            plan["run_command"] = [
                "python",
                "-c",
                "import pathlib; p=pathlib.Path('index.html'); "
                "assert p.is_file(), 'index.html missing'; print('OK')",
            ]
        else:
            plan["run_command"] = ["python", "main.py"]


def _save_plan_manifest(project_dir: Path, plan: dict[str, Any]) -> None:
    p = project_dir / ".blue_project.json"
    p.write_text(json.dumps(plan, indent=2), encoding="utf-8")


def _load_plan_manifest(project_dir: Path) -> dict[str, Any] | None:
    p = project_dir / ".blue_project.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def plan_project(description: str, model: str) -> tuple[dict[str, Any], str]:
    """Return (plan dict, human-readable plan for confirmation)."""
    user = f"Project request:\n{description.strip()}\n"
    raw = _chat_coder(
        [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": user},
        ],
        model,
    )
    plan = _extract_json_object(raw)
    if not isinstance(plan.get("files"), list) or not plan["files"]:
        raise ValueError("Plan missing files list, sir.")
    pname = _slug_project_name(str(plan.get("project_name", "Project")))
    plan["project_name"] = pname
    _normalize_plan(plan)
    lines = [
        f"Project name: {pname}",
        f"Kind: {plan.get('kind', '?')}",
        f"Summary: {plan.get('summary', '')}",
        "Files to create:",
    ]
    for fmeta in plan["files"]:
        lines.append(
            f"  - {fmeta.get('path')}: {fmeta.get('purpose', '')}"
        )
    lines.append(f"Run command: {plan.get('run_command', [])}")
    return plan, "\n".join(lines)


def set_pending(description: str, plan: dict[str, Any], formatted: str) -> None:
    global _pending
    _pending = PendingBuild(description=description, plan=plan, formatted_plan=formatted)


def start_build_flow(description: str, model: str) -> str:
    """Create plan and store pending; return text for user (TTS)."""
    note = ""
    if get_pending() is not None:
        note = "Discarding the previous draft plan.\n"
    plan, formatted = plan_project(description, model)
    set_pending(description, plan, formatted)
    return (
        note
        + f"Here is the proposed plan, sir.\n{formatted}\n"
        "Say confirm build, proceed, or yes to generate and test the project. "
        "Say cancel to abort."
    )


def _parse_file_blocks(text: str) -> dict[str, str]:
    pattern = re.compile(
        r"===FILE:\s*([^\n]+?)\s*===\s*(.*?)===ENDFILE===",
        re.DOTALL | re.IGNORECASE,
    )
    out: dict[str, str] = {}
    for m in pattern.finditer(text):
        rel = m.group(1).strip().replace("\\", "/")
        # path traversal guard
        parts = Path(rel).parts
        if ".." in parts or rel.startswith("/"):
            continue
        body = m.group(2).strip("\n")
        if body.startswith("```"):
            body = re.sub(r"^```\w*\s*", "", body)
            body = re.sub(r"\s*```$", "", body)
        out[rel] = body
    return out


def _generate_code(plan: dict[str, Any], model: str) -> dict[str, str]:
    plan_json = json.dumps(plan, indent=2)
    user = f"Implement this plan now.\n\n{plan_json}\n"
    raw = _chat_coder(
        [
            {"role": "system", "content": CODER_SYSTEM},
            {"role": "user", "content": user},
        ],
        model,
    )
    files = _parse_file_blocks(raw)
    expected = {str(f["path"]).replace("\\", "/") for f in plan.get("files", [])}
    got = set(files.keys())
    if not got:
        raise ValueError("Model returned no FILE blocks, sir.")
    missing = expected - got
    if missing:
        # one retry with explicit missing list
        retry = _chat_coder(
            [
                {"role": "system", "content": CODER_SYSTEM},
                {
                    "role": "user",
                    "content": user
                    + f"\nYou missed these files (emit FILE blocks for each): {sorted(missing)}\n",
                },
            ],
            model,
        )
        files.update(_parse_file_blocks(retry))
    return files


def _write_project(project_dir: Path, files: dict[str, str]) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        path = (project_dir / rel).resolve()
        if not str(path).startswith(str(project_dir.resolve())):
            raise ValueError(f"Unsafe path {rel}, sir.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + ("\n" if not content.endswith("\n") else ""), encoding="utf-8")


def _py_compile_all(project_dir: Path) -> tuple[int, str]:
    errors: list[str] = []
    for py in project_dir.rglob("*.py"):
        if ".venv" in py.parts:
            continue
        cp = subprocess.run(
            [sys.executable, "-m", "py_compile", str(py)],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if cp.returncode != 0:
            errors.append(f"{py.relative_to(project_dir)}: {cp.stderr or cp.stdout}")
    if errors:
        return 1, "\n".join(errors)
    return 0, ""


def _run_plan_command(project_dir: Path, plan: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    cmd = plan.get("run_command") or ["python", "main.py"]
    if isinstance(cmd, str):
        cmd = cmd.split()
    # Windows: use same python for `python` if listed as first token
    if cmd and cmd[0].lower() == "python":
        cmd = [sys.executable] + cmd[1:]
    return subprocess.run(
        cmd,
        cwd=str(project_dir),
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT,
        shell=False,
    )


def _fix_with_model(
    project_dir: Path,
    plan: dict[str, Any],
    attempt: int,
    stderr_text: str,
    stdout_text: str,
    model: str,
) -> dict[str, str]:
    """Ask model for FILE blocks patching relevant files."""
    file_snips: list[str] = []
    for fmeta in plan.get("files", [])[:12]:
        rel = str(fmeta.get("path", "")).replace("\\", "/")
        p = project_dir / rel
        if p.is_file():
            body = p.read_text(encoding="utf-8", errors="replace")
            file_snips.append(
                f"===PATH {rel}===\n{body[:12000]}\n===ENDPATH==="
            )
    ctx = "\n\n".join(file_snips)
    user = (
        f"Fix attempt {attempt} / {MAX_FIX_ATTEMPTS}. The run failed.\n"
        f"STDOUT:\n{stdout_text[:4000]}\n\nSTDERR:\n{stderr_text[:8000]}\n\n"
        f"Emit complete fixed files as ===FILE: path === ... ===ENDFILE=== blocks.\n"
        f"Only change files that need fixing.\n\nCurrent files:\n{ctx}"
    )
    raw = _chat_coder(
        [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}],
        model,
    )
    return _parse_file_blocks(raw)


def run_until_green(
    project_dir: Path, plan: dict[str, Any], model: str
) -> tuple[bool, str]:
    """Compile Python, run plan command, fix up to MAX_FIX_ATTEMPTS. Returns (ok, log)."""
    logs: list[str] = []
    kind = str(plan.get("kind", ""))
    for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
        if kind.startswith("python"):
            code, err_txt = _py_compile_all(project_dir)
            if code != 0:
                print(f"[Coder] Fix attempt {attempt}: py_compile issues", flush=True)
                logs.append(f"Attempt {attempt}: py_compile\n{err_txt}")
                patches = _fix_with_model(
                    project_dir, plan, attempt, err_txt, "", model
                )
                if not patches:
                    logs.append("No patches returned, sir.")
                    continue
                _write_project(project_dir, patches)
                continue

        cp = _run_plan_command(project_dir, plan)
        out = (cp.stdout or "") + (cp.stderr or "")
        if cp.returncode == 0:
            logs.append(f"Run succeeded after attempt {attempt}.\n{out[:1500]}")
            return True, "\n".join(logs)

        print(
            f"[Coder] Fix attempt {attempt}: exit {cp.returncode} — invoking model",
            flush=True,
        )
        logs.append(
            f"Attempt {attempt}: exit {cp.returncode}\nstdout:\n{cp.stdout}\nstderr:\n{cp.stderr}"
        )
        patches = _fix_with_model(
            project_dir,
            plan,
            attempt,
            cp.stderr or "",
            cp.stdout or "",
            model,
        )
        if not patches:
            logs.append("Model returned no patches.")
            continue
        _write_project(project_dir, patches)

    return False, "\n".join(logs)


def open_in_vscode(project_dir: Path) -> None:
    try:
        subprocess.Popen(
            ["code", str(project_dir)],
            shell=False,
            cwd=str(project_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as e:
        raise RuntimeError(
            "Could not run `code` on the PATH. Install VS Code 'Shell Command: Install code command', sir."
        ) from e


def execute_pending(model: str) -> str:
    """Write files, test/fix, open VS Code. Clears pending on success or failure."""
    global _pending
    if not _pending:
        return "There is no pending build to execute, sir."
    pb = _pending
    _pending = None
    pname = _slug_project_name(str(pb.plan.get("project_name", "Project")))
    project_dir = PROJECTS_ROOT / pname
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        print(f"[Coder] Generating code for {pname}...", flush=True)
        files = _generate_code(pb.plan, model)
        _write_project(project_dir, files)
        _save_plan_manifest(project_dir, pb.plan)
        ok, log = run_until_green(project_dir, pb.plan, model)
        memory.log_task(
            tool="coder_build",
            success=ok,
            detail=f"{pname} {'ok' if ok else 'failed'}",
        )
        if ok:
            try:
                open_in_vscode(project_dir)
                vscode_msg = "Opened the folder in VS Code, sir."
            except Exception as e:
                vscode_msg = f"VS Code launch failed: {e}"
            return (
                f"Build finished at {project_dir}. Tests passed.\n{vscode_msg}\n"
                f"Details:\n{log[-2500:]}"
            )
        return (
            f"Build stopped after {MAX_FIX_ATTEMPTS} fix attempts, sir. "
            f"Review the project at {project_dir}.\nLast log:\n{log[-3500:]}"
        )
    except Exception as e:
        memory.log_task(tool="coder_build", success=False, detail=str(e)[:500])
        return f"Build failed, sir: {e}"


# --- Fix single file ---


def resolve_project_path(filename: str) -> tuple[Path, Path] | None:
    """Return (project_dir, file_path) if file found under Projects."""
    root = PROJECTS_ROOT.resolve()
    name = filename.strip().strip('"').strip("'")
    p = Path(name)
    if p.is_file():
        pr = p.resolve()
        if root in pr.parents or pr.parent == root:
            return pr.parent, pr
    base = Path(name).name
    for project in PROJECTS_ROOT.iterdir():
        if not project.is_dir():
            continue
        cand = project / name
        if cand.is_file():
            return project, cand
        for found in project.rglob(base):
            if found.is_file():
                return project, found
    return None


def fix_error_in_file(filename: str, model: str) -> str:
    resolved = resolve_project_path(filename)
    if not resolved:
        return (
            f"Could not find {filename!r} under {PROJECTS_ROOT}, sir. "
            "Give a path or filename inside Projects."
        )
    project_dir, target = resolved
    body = target.read_text(encoding="utf-8", errors="replace")
    rel = str(target.relative_to(project_dir)).replace("\\", "/")
    if target.suffix.lower() != ".py":
        user = (
            f"Fix obvious errors in this file. Output the full fixed file as one block:\n"
            f"===FILE: {rel}===\n...content...\n===ENDFILE===\n\n{body[:20000]}"
        )
        raw = _chat_coder(
            [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}],
            model,
        )
        patches = _parse_file_blocks(raw)
        if not patches:
            return "Model did not return a fix, sir."
        if rel not in patches and len(patches) == 1:
            patches = {rel: next(iter(patches.values()))}
        elif rel not in patches:
            return "Model did not return the expected file path, sir."
        _write_project(project_dir, {rel: patches[rel]})
        memory.log_task(tool="coder_fix_file", success=True, detail=rel)
        return f"Updated {rel}, sir. Review in VS Code."

    cp = subprocess.run(
        [sys.executable, "-m", "py_compile", str(target)],
        cwd=str(project_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    err = cp.stderr or cp.stdout or "(no py_compile output)"
    plan_stub = {
        "project_name": project_dir.name,
        "kind": "python_script",
        "files": [{"path": rel, "purpose": "fix target"}],
        "run_command": ["python", "-m", "py_compile", rel],
    }
    patches = _fix_with_model(project_dir, plan_stub, 1, err, "", model)
    if not patches:
        return "Model did not return a fix, sir."
    _write_project(project_dir, patches)
    cp2 = subprocess.run(
        [sys.executable, "-m", "py_compile", str(target)],
        cwd=str(project_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    memory.log_task(
        tool="coder_fix_file",
        success=cp2.returncode == 0,
        detail=rel,
    )
    if cp2.returncode == 0:
        return f"Updated {rel} and py_compile passes, sir."
    return f"Applied a patch to {rel}, sir, but py_compile still reports:\n{cp2.stderr or cp2.stdout}"


# --- Add feature ---


def find_project_dir(project_name: str) -> Path | None:
    q = project_name.strip().lower()
    if not q:
        return None
    best: Path | None = None
    for p in PROJECTS_ROOT.iterdir():
        if not p.is_dir():
            continue
        n = p.name.lower()
        if n == q or q in n or n in q:
            if best is None or len(p.name) <= len(best.name):
                best = p
    return best


def _read_project_context(project_dir: Path, max_chars: int = 24000) -> str:
    chunks: list[str] = []
    total = 0
    for path in sorted(project_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".py", ".html", ".css", ".js", ".md", ".json"}:
            continue
        if ".venv" in path.parts or "node_modules" in path.parts:
            continue
        rel = path.relative_to(project_dir)
        text = path.read_text(encoding="utf-8", errors="replace")
        block = f"=== {rel} ===\n{text}\n"
        if total + len(block) > max_chars:
            break
        chunks.append(block)
        total += len(block)
    return "\n".join(chunks)


def add_feature(project_name: str, feature: str, model: str) -> str:
    pd = find_project_dir(project_name)
    if not pd:
        return f"Project {project_name!r} not found under {PROJECTS_ROOT}, sir."
    ctx = _read_project_context(pd)
    user = (
        f"Existing project at {pd.name}.\n"
        f"User wants this feature: {feature.strip()}\n\n"
        "Read context and output ===FILE: path === ... ===ENDFILE=== blocks for changed or new files only.\n"
        f"Context:\n{ctx}"
    )
    raw = _chat_coder(
        [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": user}],
        model,
    )
    files = _parse_file_blocks(raw)
    if not files:
        return "No file updates produced, sir."
    _write_project(pd, files)
    plan_stub = _load_plan_manifest(pd) or {
        "project_name": pd.name,
        "kind": "python_cli",
        "summary": "feature",
        "files": [],
        "run_command": ["python", "main.py"],
    }
    _normalize_plan(plan_stub)
    plan_stub["files"] = [{"path": k, "purpose": "touch"} for k in files]
    ok, log = run_until_green(pd, plan_stub, model)
    memory.log_task(tool="coder_feature", success=ok, detail=pd.name)
    try:
        open_in_vscode(pd)
    except Exception:
        pass
    return f"Feature applied under {pd}. Success: {ok}, sir.\n{log[-2000:]}"
