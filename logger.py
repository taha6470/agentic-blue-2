"""Blue application logging: daily files, 30-day retention, command/action/error helpers."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"

_logger: logging.Logger | None = None
_logger_day: str | None = None


class _UTCFormatter(logging.Formatter):
    converter = time.gmtime


SAFE_PREFIX = re.compile(r"^blue_\d{4}-\d{2}-\d{2}\.log$")


def current_log_file() -> Path:
    day = datetime.now(timezone.utc).date().isoformat()
    return LOG_DIR / f"blue_{day}.log"


def prune_old_logs(max_age_days: int = 30) -> int:
    """Delete blue_YYYY-MM-DD.log files older than max_age_days. Returns count removed."""
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for p in LOG_DIR.iterdir():
        if not p.is_file() or not SAFE_PREFIX.match(p.name):
            continue
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def get_logger(name: str = "blue") -> logging.Logger:
    """Rotates to a new file when the UTC date changes."""
    global _logger, _logger_day
    day = datetime.now(timezone.utc).date().isoformat()
    if _logger is not None and _logger_day == day:
        return _logger
    if _logger is not None:
        for h in _logger.handlers[:]:
            h.close()
            _logger.removeHandler(h)
        _logger = None
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    prune_old_logs()
    lg = logging.getLogger(name)
    lg.setLevel(logging.DEBUG)
    lg.handlers.clear()
    path = current_log_file()
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fmt = _UTCFormatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    _logger = lg
    _logger_day = day
    return lg


def log(msg: str, *, level: int = logging.INFO) -> None:
    get_logger().log(level, msg)


def log_command(text: str) -> None:
    get_logger().info("command: %s", text[:2000])


def log_action(tool: str, detail: str) -> None:
    get_logger().info("action: %s | %s", tool, detail[:1500])


def log_error(where: str, exc: BaseException) -> None:
    get_logger().error(
        "%s: %s",
        where,
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
