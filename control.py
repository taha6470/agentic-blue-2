"""Mouse, keyboard, screenshots, and app launch via PyAutoGUI (Windows-friendly delays)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pyautogui

# Extra pause after each call for Atlas / busy desktops
_ACTION_PAUSE = 0.22
pyautogui.PAUSE = 0.12
pyautogui.FAILSAFE = True


def _rest() -> None:
    time.sleep(_ACTION_PAUSE)


def open_application(name: str) -> None:
    """Open an application using the same mechanism as Win+R / Start (cmd start)."""
    name = name.strip()
    if not name:
        raise ValueError("Application name is empty, sir.")
    # start "" <name> — empty quoted title for Window 10 `start`
    subprocess.Popen(
        ["cmd", "/c", "start", "", name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _rest()


def click(
    x: int,
    y: int,
    *,
    button: str = "left",
    clicks: int = 1,
) -> None:
    pyautogui.click(x, y, clicks=clicks, button=button)
    _rest()


def type_text(text: str, *, interval: float = 0.02) -> None:
    if not text:
        return
    pyautogui.write(text, interval=interval)
    _rest()


def press_key(key: str, *, presses: int = 1) -> None:
    pyautogui.press(key, presses=presses)
    _rest()


def hotkey(*keys: str) -> None:
    pyautogui.hotkey(*keys)
    _rest()


def scroll(clicks: int) -> None:
    pyautogui.scroll(clicks)
    _rest()


def drag(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    duration: float = 0.35,
) -> None:
    pyautogui.moveTo(x1, y1)
    pyautogui.dragTo(x2, y2, duration=duration, button="left")
    _rest()


def take_screenshot(path: str | Path | None = None) -> Path:
    """Capture full screen; default path under project ./screenshots."""
    base = Path(__file__).resolve().parent / "screenshots"
    base.mkdir(parents=True, exist_ok=True)
    if path:
        out = Path(path)
        if not out.is_absolute():
            out = base / out
    else:
        out = base / f"shot_{int(time.time())}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img = pyautogui.screenshot()
    img.save(str(out))
    _rest()
    return out.resolve()
