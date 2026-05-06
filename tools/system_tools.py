"""System telemetry: RAM, CPU, optional GPU, LM Studio API reachability."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

RAM_TARGET_GIB = float(os.environ.get("BLUE_RAM_TARGET_GIB", "8"))


def _lm_studio_models_ping(timeout: float = 3.0) -> tuple[bool, str]:
    import brain

    url = f"{brain.LM_STUDIO_BASE_URL.rstrip('/')}/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            try:
                data = json.loads(body)
                models = data.get("data") if isinstance(data, dict) else None
                n = len(models) if isinstance(models, list) else 0
                return True, f"OK ({n} model entries reported)" if n else "OK (empty list)"
            except json.JSONDecodeError:
                return True, "OK (non-JSON body)"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except urllib.error.URLError as e:
        return False, f"unreachable ({e.reason})"
    except Exception as e:
        return False, str(e)


def _gputil_summary() -> str:
    try:
        import GPUtil  # type: ignore

        gpus = GPUtil.getGPUs()
        if not gpus:
            return "  GPUtil: no NVIDIA GPUs enumerated."
        parts = []
        for g in gpus[:4]:
            parts.append(
                f"{g.name} load={g.load * 100:.0f}% mem={g.memoryUsed}/{g.memoryTotal}MB"
            )
        return "  GPUtil (NVIDIA): " + "; ".join(parts)
    except Exception as e:
        return f"  GPUtil: not available ({e}). AMD GPUs: use Task Manager / Adrenalin."


def blue_status_check() -> str:
    """
    RAM/CPU via psutil; LM Studio ``/v1/models``; optional GPUtil for NVIDIA.
    Interprets ``target`` as: Blue Python process RSS should stay well under BLUE_RAM_TARGET_GIB when idle.
    """
    lines: list[str] = [
        "Blue status check (telemetry), sir:",
        "",
    ]

    try:
        import psutil

        proc = psutil.Process(os.getpid())
        rss_gib = proc.memory_info().rss / (1024**3)
        vm = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=0.15)
        lines.append(f"  CPU usage (system): {cpu:.1f}%")
        lines.append(
            f"  System RAM: {vm.percent}% used, {vm.available / (1024**3):.2f} GiB available"
        )
        lines.append(
            f"  This process RSS: {rss_gib:.2f} GiB (keep main worker under ~{RAM_TARGET_GIB} GiB overhead when practical)"
        )
    except Exception as e:
        lines.append(f"  psutil: {e}")

    lines.append("")
    import brain

    ok, msg = _lm_studio_models_ping()
    ep = f"{brain.LM_STUDIO_BASE_URL.rstrip('/')}/models"
    lines.append(f"  LM Studio API ({ep}): {'UP' if ok else 'DOWN'} — {msg}")

    lines.append("")
    lines.append(_gputil_summary())

    lines.append("")
    lines.append(f"  Project root: {Path(__file__).resolve().parents[1]}")

    return "\n".join(lines)
