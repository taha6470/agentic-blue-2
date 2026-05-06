"""Module health and LLM latency tracking for status / performance commands."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

MAX_LAT_SAMPLES = 20


@dataclass
class ModuleInfo:
    status: str = "ok"  # ok | error | recovering
    last_error: str | None = None
    last_change: float = field(default_factory=time.time)
    error_count: int = 0


_lock = threading.Lock()
_modules: dict[str, ModuleInfo] = {}
_latencies: deque[float] = deque(maxlen=MAX_LAT_SAMPLES)
_recovery_timers: dict[str, threading.Timer] = {}


def _default_modules() -> None:
    with _lock:
        for name in (
            "voice",
            "brain",
            "memory",
            "vault",
            "coder",
            "youtube",
            "screen",
            "control",
        ):
            _modules.setdefault(name, ModuleInfo())


_default_modules()


def touch_ok(name: str) -> None:
    with _lock:
        _modules.setdefault(name, ModuleInfo())
        _modules[name].status = "ok"
        _modules[name].last_error = None
        _modules[name].last_change = time.time()


def touch_error(name: str, err: str, *, recover_sec: float = 5.0) -> None:
    old = _recovery_timers.pop(name, None)
    if old:
        old.cancel()

    with _lock:
        _modules.setdefault(name, ModuleInfo())
        m = _modules[name]
        m.status = "error"
        m.last_error = err[:2000]
        m.last_change = time.time()
        m.error_count += 1

    def _recover() -> None:
        with _lock:
            mi = _modules.get(name)
            if mi:
                mi.status = "ok"
                mi.last_error = None
                mi.last_change = time.time()
        _recovery_timers.pop(name, None)

    t = threading.Timer(recover_sec, _recover)
    _recovery_timers[name] = t
    t.start()


def record_llm_seconds(seconds: float) -> None:
    if seconds > 0:
        _latencies.append(seconds)


def status_text() -> str:
    with _lock:
        lines = ["Blue module status, sir:"]
        for name in sorted(_modules.keys()):
            m = _modules[name]
            extra = f" ({m.last_error})" if m.last_error else ""
            lines.append(f"  {name}: {m.status}{extra}")
    return "\n".join(lines)


def performance_text() -> str:
    import logger

    lines: list[str] = ["Blue performance snapshot, sir:", ""]
    lines.append("DirectML / GPU:")
    lines.append(
        "  Whisper command path: torch-directml when BLUE_WHISPER_DISABLE_TORCH_DML is unset; "
        "faster-whisper may use CUDA or CPU (see voice.py)."
    )
    lines.append(
        "  Vault embeddings: sentence-transformers via torch_directml.device() unless BLUE_VAULT_CPU=1."
    )
    lines.append(
        "  LLM (brain/vision): LM Studio OpenAI API — GPU use follows LM Studio / drivers."
    )
    lines.append("")

    try:
        import psutil

        p = psutil.Process()
        rss = p.memory_info().rss / (1024**3)
        vm = psutil.virtual_memory()
        lines.append(
            f"  Python RSS: {rss:.2f} GiB (target under ~8 GiB depending on models loaded)."
        )
        lines.append(
            f"  System RAM: {vm.percent}% used, {vm.available / (1024**3):.1f} GiB available."
        )
    except Exception as e:
        lines.append(f"  psutil unavailable: {e}")

    if _latencies:
        avg = sum(_latencies) / len(_latencies)
        mx = max(_latencies)
        lines.append("")
        lines.append(
            f"  Recent LLM round-trips (last {len(_latencies)}): avg {avg:.2f}s, max {mx:.2f}s "
            "(simple replies under 3s depend on model, context, and GPU)."
        )
    else:
        lines.append("")
        lines.append("  No LLM timings recorded yet this session.")

    lines.append("")
    lines.append(f"  Log file: {logger.current_log_file()}")
    return "\n".join(lines)


def run_shielded(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run fn with error logging and health touch."""
    import logger as app_logger

    try:
        out = fn(*args, **kwargs)
        touch_ok(name)
        return out
    except Exception as e:
        app_logger.log_error(f"module {name}", e)
        touch_error(name, str(e))
        raise
