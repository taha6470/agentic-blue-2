"""Video generation pipeline (script, TTS, FFmpeg). Stub entry for voice routing."""

from __future__ import annotations

from pathlib import Path


def render_timeline(project_dir: str | Path) -> Path:
    """Compose clips with FFmpeg. Stub."""
    raise NotImplementedError("Define timeline format and call ffmpeg subprocess.")


def run_pipeline(topic: str, *, model: str | None = None) -> str:
    """
    Full faceless-video pipeline (Phase 7) lives here when enabled.
    Voice command wires through main._try_youtube_command.
    """
    _ = model  # reserved for script generation via LM Studio
    return (
        f"The YouTube automation pipeline for {topic!r} is not fully deployed in this "
        "workspace yet, sir. Implement script/TTS/Pexels/FFmpeg steps in youtube.py "
        "and set PEXELS_API_KEY when ready."
    )
