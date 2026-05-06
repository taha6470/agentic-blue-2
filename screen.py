"""Screen capture + LM Studio vision (OpenAI multimodal) for Blue."""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any

import pyautogui
from PIL import Image

import brain

_WATCH_POLL_DEFAULT = 1.5


def capture_screen(
    region: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Capture full screen or ``region`` as (left, top, width, height)."""
    if region is not None:
        left, top, w, h = region
        if w <= 0 or h <= 0:
            raise ValueError("Region width and height must be positive, sir.")
        return pyautogui.screenshot(region=(int(left), int(top), int(w), int(h)))
    return pyautogui.screenshot()


def image_to_jpeg_base64(img: Image.Image, *, quality: int = 88) -> str:
    """Encode image as JPEG for OpenAI vision ``data:image/jpeg;base64,...`` URLs."""
    buf = io.BytesIO()
    rgb = img.convert("RGB")
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def vision_chat(prompt: str, jpeg_b64: str, model: str | None = None) -> str:
    """Single-turn vision request via OpenAI-compatible chat (LM Studio)."""
    m = model or brain.DEFAULT_MODEL
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{jpeg_b64}",
                },
            },
        ],
    }
    data = brain.chat([message], model=m)
    return (data.get("message") or {}).get("content") or ""


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object in model reply: {text[:200]!r}…")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError(f"Unbalanced JSON in model reply: {text[:200]!r}…")


def describe_screen(
    region: tuple[int, int, int, int] | None = None,
    *,
    model: str | None = None,
) -> str:
    """Capture screen (or region) and return a full visual description."""
    img = capture_screen(region)
    b64 = image_to_jpeg_base64(img)
    prompt = (
        "You are helping a desktop assistant named Blue. "
        "Describe everything important visible on this screenshot in clear, structured detail: "
        "active windows, key UI controls, dialogs, notifications, and any error or status text. "
        "Be thorough but organized."
    )
    return vision_chat(prompt, b64, model=model).strip()


def find_element(
    description: str,
    region: tuple[int, int, int, int] | None = None,
    *,
    model: str | None = None,
) -> tuple[int, int]:
    """
    Locate a UI element by description; return screen pixel (x, y) for its center.
    """
    description = description.strip()
    if not description:
        raise ValueError("Element description is empty, sir.")

    if region is not None:
        left, top, rw, rh = int(region[0]), int(region[1]), int(region[2]), int(region[3])
        img = capture_screen(region)
        b64 = image_to_jpeg_base64(img)
        prompt = (
            f'The user needs to click this UI element: "{description}".\n'
            f"This image is a screen crop of width {rw} and height {rh}; "
            "(0,0) is the top-left of this image.\n"
            "Return ONLY raw JSON, no markdown: "
            '{"x": <integer>, "y": <integer>} '
            "for the center of the element **in this image's coordinate system**."
        )
        raw = vision_chat(prompt, b64, model=model)
        data = _extract_json_object(raw)
        lx = int(data["x"])
        ly = int(data["y"])
        x = left + max(0, min(lx, rw - 1))
        y = top + max(0, min(ly, rh - 1))
    else:
        img = capture_screen(None)
        b64 = image_to_jpeg_base64(img)
        prompt = (
            f'The user needs to click this UI element: "{description}".\n'
            "This image is a full-screen capture; (0,0) is top-left of the monitor.\n"
            "Return ONLY raw JSON: "
            '{"x": <integer>, "y": <integer>} for the center in full-screen pixels.'
        )
        raw = vision_chat(prompt, b64, model=model)
        data = _extract_json_object(raw)
        x = int(data["x"])
        y = int(data["y"])

    sw, sh = pyautogui.size()
    x = max(0, min(x, sw - 1))
    y = max(0, min(y, sh - 1))
    return x, y


def find_element_and_click(
    description: str,
    region: tuple[int, int, int, int] | None = None,
    *,
    model: str | None = None,
) -> tuple[int, int]:
    """Resolve element and click via ``control``."""
    import control

    x, y = find_element(description, region, model=model)
    control.click(x, y)
    return x, y


def read_text_on_screen(
    region: tuple[int, int, int, int] | None = None,
    *,
    model: str | None = None,
) -> str:
    """Transcribe visible on-screen text (errors, labels, dialogs)."""
    img = capture_screen(region)
    b64 = image_to_jpeg_base64(img)
    prompt = (
        "Extract ALL readable text visible in this screenshot. "
        "Preserve rough reading order (top-to-bottom, left-to-right). "
        "Include error codes and button labels. "
        "If there is no text, say so plainly."
    )
    return vision_chat(prompt, b64, model=model).strip()


def watch_for(
    description: str,
    timeout: float = 60.0,
    *,
    poll_interval: float = _WATCH_POLL_DEFAULT,
    model: str | None = None,
) -> bool:
    """
    Poll the live screen until the scene matches ``description`` or ``timeout`` seconds elapse.
    """
    description = description.strip()
    if not description:
        raise ValueError("watch_for description is empty, sir.")
    deadline = time.monotonic() + float(timeout)
    poll_interval = max(0.5, float(poll_interval))

    while time.monotonic() < deadline:
        b64 = image_to_jpeg_base64(capture_screen(None))
        prompt = (
            f'Consider whether this screen clearly shows, contains, or has finished loading: "{description}".\n'
            'Reply with ONLY this JSON object: {"match": true} or {"match": false} — no other text.'
        )
        raw = vision_chat(prompt, b64, model=model)
        try:
            data = _extract_json_object(raw)
            if data.get("match") is True:
                return True
        except (ValueError, json.JSONDecodeError, KeyError):
            low = raw.lower()
            if "true" in low and "match" in low:
                return True
        time.sleep(poll_interval)
    return False


def wait_visible_then_find_click(
    wait_description: str,
    click_description: str,
    timeout: float = 120.0,
    *,
    poll_interval: float = _WATCH_POLL_DEFAULT,
    model: str | None = None,
) -> tuple[int, int]:
    """Wait until ``wait_description`` matches, then locate and click ``click_description``."""
    found = watch_for(
        wait_description,
        timeout=timeout,
        poll_interval=poll_interval,
        model=model,
    )
    if not found:
        raise TimeoutError(
            f"Timeout waiting for screen to match: {wait_description!r}, sir."
        )
    time.sleep(0.35)
    return find_element_and_click(click_description, None, model=model)
