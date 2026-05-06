"""System tray launcher: spawns Blue main worker; menu Terminal / Status / Shutdown."""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

try:
    import pystray
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    pystray = None  # type: ignore
    Image = ImageDraw = ImageFont = None  # type: ignore

_worker: subprocess.Popen | None = None


def _make_icon():
    sz = 64
    img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.rectangle(
        [3, 3, sz - 4, sz - 4],
        fill=(30, 90, 220, 255),
        outline=(15, 45, 140, 255),
        width=2,
    )
    try:
        font = ImageFont.truetype("segoeui.ttf", 40)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", 40)
        except OSError:
            font = ImageFont.load_default()
    dr.text((16, 8), "B", fill=(255, 255, 255, 255), font=font)
    return img


def _spawn_worker() -> None:
    global _worker
    if _worker is not None and _worker.poll() is None:
        return
    env = os.environ.copy()
    env["BLUE_SKIP_TRAY"] = "1"
    flags = 0
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    _worker = subprocess.Popen(
        [sys.executable, str(ROOT / "main.py")],
        cwd=str(ROOT),
        env=env,
        creationflags=flags,
    )
    print(f"[Tray] Started Blue worker PID {_worker.pid}", flush=True)


def _terminate_worker() -> None:
    global _worker
    if _worker is None:
        return
    if _worker.poll() is not None:
        _worker = None
        return
    _worker.terminate()
    try:
        _worker.wait(timeout=10)
    except subprocess.TimeoutExpired:
        _worker.kill()
    _worker = None


atexit.register(_terminate_worker)


def _open_terminal() -> None:
    try:
        subprocess.Popen(
            ["cmd.exe", "/K"],
            cwd=str(ROOT),
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
    except OSError as e:
        print(f"[Tray] Terminal: {e}", flush=True)


def _status_text() -> str:
    lines: list[str] = []
    if _worker is None:
        lines.append("Worker: not started.")
    elif _worker.poll() is None:
        lines.append(f"Worker: running (PID {_worker.pid}).")
    else:
        lines.append(f"Worker: exited (code {_worker.returncode}).")
    try:
        from tools.system_tools import blue_status_check

        lines.append("")
        lines.append(blue_status_check())
    except Exception as e:
        lines.append(f"Telemetry error: {e}")
    return "\n".join(lines)


def _on_status(_icon, _item) -> None:
    print(f"[Tray] {_status_text()}", flush=True)


def _on_shutdown(_icon, _item) -> None:
    print("[Tray] Shutting down Blue worker.", flush=True)
    _terminate_worker()
    _icon.stop()


def main() -> None:
    global _worker
    if pystray is None:
        print("[Tray] pystray/Pillow missing. pip install pystray Pillow", flush=True)
        print("[Tray] Falling back to direct main.py", flush=True)
        env = os.environ.copy()
        env.pop("BLUE_SKIP_TRAY", None)
        subprocess.run([sys.executable, str(ROOT / "main.py")], cwd=str(ROOT), env=env)
        return

    _spawn_worker()
    menu = pystray.Menu(
        pystray.MenuItem("Open terminal", lambda i, it: _open_terminal()),
        pystray.MenuItem("Status", _on_status),
        pystray.MenuItem("Shutdown Blue", _on_shutdown),
    )
    icon = pystray.Icon("blue_v2", _make_icon(), "Blue v2", menu)

    icon.run()


if __name__ == "__main__":
    main()
