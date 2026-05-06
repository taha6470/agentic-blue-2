"""BLUE worker: voice, memory, vault, coder; launched by tray_app or directly."""

from __future__ import annotations

import collections
import json
import re
import sys
import time
from typing import Any

import blue_health
import brain
import coder
import control
import memory
import screen
import vault
import logger as blue_logger
import voice

_SESSION_EXCHANGES: collections.deque[tuple[str, str]] = collections.deque(maxlen=20)


def _try_system_command(line: str) -> str | None:
    lo = line.strip().lower()
    if lo in ("blue status", "blue module status", "status blue"):
        return blue_health.status_text()
    if lo in ("blue performance", "blue perf", "performance blue"):
        return blue_health.performance_text()
    if lo in (
        "blue telemetry",
        "blue status check",
        "system status check",
        "blue system check",
    ):
        try:
            from tools.system_tools import blue_status_check

            return blue_status_check()
        except Exception as e:
            return f"Telemetry failed, sir: {e}"
    return None


def _region_from_args(args: dict) -> tuple[int, int, int, int] | None:
    r = args.get("region")
    if not r:
        return None
    if len(r) != 4:
        raise ValueError("region must be [left, top, width, height], sir.")
    return int(r[0]), int(r[1]), int(r[2]), int(r[3])


def _run_action(spec: dict) -> str:
    tool = spec.get("tool")
    args = spec.get("args") or {}
    if tool == "open_app":
        control.open_application(str(args["name"]))
        return f"Opened application: {args['name']}"
    if tool == "click":
        control.click(
            int(args["x"]),
            int(args["y"]),
            button=str(args.get("button", "left")),
        )
        return f"Clicked at ({args['x']}, {args['y']})"
    if tool == "type_text":
        interval = float(args.get("interval", 0.02))
        control.type_text(str(args["text"]), interval=interval)
        return "Typed supplied text"
    if tool == "screenshot":
        p = control.take_screenshot(args.get("path"))
        return f"Screenshot saved: {p}"
    if tool == "scroll":
        control.scroll(int(args["clicks"]))
        return f"Scrolled {args['clicks']} clicks"
    if tool == "drag":
        control.drag(
            int(args["x1"]),
            int(args["y1"]),
            int(args["x2"]),
            int(args["y2"]),
            duration=float(args.get("duration", 0.35)),
        )
        return "Drag completed"
    if tool == "hotkey":
        keys = args["keys"]
        if isinstance(keys, str):
            keys = [keys]
        control.hotkey(*[str(k) for k in keys])
        return f"Hotkey: {'+'.join(keys)}"

    if tool == "vision_describe":
        reg = _region_from_args(args)
        text = screen.describe_screen(reg)
        return f"Vision description: {text}"
    if tool == "vision_find":
        reg = _region_from_args(args)
        x, y = screen.find_element(str(args["description"]), reg)
        return f"Located at {x}, {y}, sir."
    if tool == "vision_find_click":
        reg = _region_from_args(args)
        x, y = screen.find_element_and_click(str(args["description"]), reg)
        return f"Clicked at {x}, {y}."
    if tool == "vision_read_text":
        reg = _region_from_args(args)
        text = screen.read_text_on_screen(reg)
        return f"On-screen text: {text}"
    if tool == "vision_watch":
        ok = screen.watch_for(
            str(args["description"]),
            timeout=float(args.get("timeout_seconds", 60)),
        )
        return "Condition appeared." if ok else "Timed out waiting."
    if tool == "vision_wait_click":
        x, y = screen.wait_visible_then_find_click(
            str(args["wait_description"]),
            str(args["click_description"]),
            timeout=float(args.get("timeout_seconds", 120)),
        )
        return f"Clicked at {x}, {y} after wait."

    return f"Unknown tool: {tool!r}"


_DIRECT_VISION_PATTERNS: list[tuple[re.Pattern[str], list[dict[str, Any]]]] = [
    (
        re.compile(
            r"what\s+(is|\'s)\s+on\s+(my\s+)?screen",
            re.IGNORECASE,
        ),
        [{"tool": "vision_describe", "args": {}}],
    ),
    (
        re.compile(
            r"find\s+the\s+search\s+bar.*click",
            re.IGNORECASE | re.DOTALL,
        ),
        [{"tool": "vision_find_click", "args": {"description": "search bar"}}],
    ),
    (
        re.compile(
            r"read\s+the\s+error\s+message.*screen",
            re.IGNORECASE | re.DOTALL,
        ),
        [{"tool": "vision_read_text", "args": {}}],
    ),
    (
        re.compile(
            r"wait\s+for\s+chrome.*address\s+bar",
            re.IGNORECASE | re.DOTALL,
        ),
        [
            {
                "tool": "vision_wait_click",
                "args": {
                    "wait_description": "Google Chrome browser window is open and visible",
                    "click_description": "address bar or omnibox URL field at top of Chrome",
                    "timeout_seconds": 120,
                },
            }
        ],
    ),
]


def _try_direct_vision(line: str) -> list[dict[str, Any]] | None:
    for pattern, actions in _DIRECT_VISION_PATTERNS:
        if pattern.search(line.strip()):
            return actions
    return None


def _try_memory_command(line: str) -> str | None:
    lo = line.strip()
    m = re.match(r"(?i)^remember\s+that\s+(.+)$", lo)
    if not m:
        m = re.match(r"(?i)^remember\s+(.+)$", lo)
    if m:
        fact = m.group(1).strip()
        memory.add_core_fact(fact)
        return f"Stored in permanent memory: {fact}, sir."
    m = re.match(r"(?i)^forget\s+that\s+(.+)$", lo)
    if not m:
        m = re.match(r"(?i)^forget\s+(.+)$", lo)
    if m:
        phrase = m.group(1).strip()
        n = memory.forget_core_fact_phrase(phrase)
        if n:
            return f"Removed {n} matching fact(s), sir."
        return "No matching fact found, sir."
    if re.search(r"(?i)what\s+do\s+you\s+remember\s+about\s+me", lo):
        return memory.format_core_facts_for_speech()
    if re.search(r"(?i)what\s+did\s+we\s+do\s+last\s+session", lo):
        s = memory.get_last_session_summary()
        return s if s else "There is no prior session summary yet, sir."
    return None


def _try_coder_command(line: str, model: str) -> str | None:
    s = line.strip()
    pend = coder.get_pending()
    if pend is not None:
        if re.match(
            r"(?i)^(yes\b|confirm\b|confirmed\b|proceed\b|go ahead\b|build it\b|approved\b|ok\b|okay\b)",
            s,
        ):
            try:
                return coder.execute_pending(model)
            except Exception as e:
                return f"Build execution failed, sir: {e}"
        if re.match(r"(?i)^(no\b|cancel\b|stop\b|abort\b)", s):
            coder.cancel_pending()
            return "Build cancelled, sir."

    m = re.match(r"(?i)^build\s+me\s+(?:a\s+|an\s+)?website\s+that\s+(.+)$", s)
    if m:
        desc = "Static multi-file website that " + m.group(1).strip().rstrip("?.")
        try:
            return coder.start_build_flow(desc, model)
        except Exception as e:
            return f"Planning failed, sir: {e}"

    m = re.match(r"(?i)^build\s+me\s+(?:a\s+|an\s+)?(.+?)\s+app\b", s)
    if m:
        desc = m.group(1).strip() + " application"
        if len(desc) < 3:
            return "Please describe the app you want, sir."
        try:
            return coder.start_build_flow(desc, model)
        except Exception as e:
            return f"Planning failed, sir: {e}"

    m = re.match(r"(?i)^fix\s+(?:the\s+)?error\s+in\s+(.+)$", s)
    if m:
        target = m.group(1).strip().strip("?.")
        try:
            return coder.fix_error_in_file(target, model)
        except Exception as e:
            return f"Fix failed, sir: {e}"

    m = re.match(
        r"(?i)^add\s+(.+)\s+to\s+(?:the\s+|my\s+)?(?:project\s+)?(.+)$",
        s,
    )
    if m:
        feature, project = m.group(1).strip(), m.group(2).strip().rstrip("?.")
        if feature and project:
            try:
                return coder.add_feature(project, feature, model)
            except Exception as e:
                return f"Feature add failed, sir: {e}"

    return None


def _try_vault_command(line: str, session: brain.BlueSession) -> str | None:
    lo = line.strip()

    m = re.match(r"(?i)^search\s+my\s+notes\s+for\s+(.+)$", lo)
    if not m:
        m = re.match(r"(?i)^what\s+did\s+i\s+write\s+about\s+(.+)$", lo)
    if m:
        topic = m.group(1).strip().rstrip("?.")
        if not topic:
            return "Please name a topic to search, sir."
        try:
            hits = vault.search_notes(topic, max_notes=3)
        except FileNotFoundError as e:
            return str(e)
        except Exception as e:
            return f"Vault search failed, sir: {e}"
        block = vault.format_hits_for_prompt(hits)
        if not block:
            return (
                f"No indexed notes matched {topic!r}, sir. "
                "Add markdown under your vault or check BLUE_VAULT_ROOT."
            )
        prompt = (
            f"The user asked what is in their notes about: {topic}. "
            "Answer using only the excerpts below; name each note. Stay concise, sir."
        )
        try:
            visible, _actions = session.respond(prompt, extra_context=block)
        except RuntimeError as e:
            return f"I cannot complete that, sir. {e}"
        return visible or "No relevant excerpts, sir."

    m = re.match(r"(?i)^summarize\s+my\s+notes\s+on\s+(.+)$", lo)
    if m:
        topic = m.group(1).strip().rstrip("?.")
        if not topic:
            return "Please name a topic to summarize, sir."
        try:
            hits = vault.search_notes(topic, max_notes=3)
        except FileNotFoundError as e:
            return str(e)
        except Exception as e:
            return f"Vault search failed, sir: {e}"
        block = vault.format_hits_for_prompt(hits)
        if not block:
            return f"No notes found on {topic!r} to summarize, sir."
        prompt = (
            f"Summarize the user's own writing about: {topic}. "
            "Use only the excerpts; do not invent. Bullet points preferred, sir."
        )
        try:
            visible, _actions = session.respond(prompt, extra_context=block)
        except RuntimeError as e:
            return f"I cannot complete that, sir. {e}"
        return visible or "Insufficient excerpt text to summarize, sir."

    m = re.match(r"(?i)^add\s+a\s+note:\s*(.+)$", lo)
    if m:
        body = m.group(1).strip()
        if not body:
            return "The note body was empty, sir."
        try:
            path = vault.create_note(body)
        except FileNotFoundError as e:
            return str(e)
        except Exception as e:
            return f"Could not create note, sir: {e}"
        try:
            rel = path.relative_to(vault.vault_root())
        except ValueError:
            rel = path
        return f"Created note at {rel}, sir."

    m = re.match(r"(?i)^append\s+to\s+(?:my\s+)?note\s+([^:]+):\s*(.+)$", lo)
    if m:
        frag, body = m.group(1).strip(), m.group(2).strip()
        if not body:
            return "Nothing to append, sir."
        try:
            path = vault.append_to_note(frag, body)
        except FileNotFoundError as e:
            return str(e)
        except Exception as e:
            return f"Append failed, sir: {e}"
        try:
            rel = path.relative_to(vault.vault_root())
        except ValueError:
            rel = path
        return f"Appended to {rel}, sir."

    return None


def _try_youtube_command(line: str, model: str) -> str | None:
    m = re.match(
        r"(?i)^make\s+a\s+youtube\s+video\s+about\s+(.+)$",
        line.strip(),
    )
    if not m:
        return None
    topic = m.group(1).strip().rstrip("?.")
    try:
        import youtube as youtube_mod
    except ImportError:
        youtube_mod = None
    if youtube_mod is None or not hasattr(youtube_mod, "run_pipeline"):
        return "The YouTube pipeline is not available in this build, sir."
    try:
        return youtube_mod.run_pipeline(topic, model=model)
    except Exception as e:
        blue_logger.log_error("youtube_pipeline", e)
        blue_health.touch_error("youtube", str(e))
        return f"YouTube pipeline failed, sir: {e}"


def _record_exchange(user_line: str, reply: str) -> None:
    _SESSION_EXCHANGES.append((user_line.strip(), reply.strip()))


def _handle_user_text(line: str, session: brain.BlueSession) -> str:
    stripped = line.strip()
    blue_logger.log_command(stripped)
    try:
        sys_reply = _try_system_command(stripped)
        if sys_reply is not None:
            blue_health.touch_ok("brain")
            _record_exchange(stripped, sys_reply)
            return sys_reply

        mem_reply = _try_memory_command(stripped)
        if mem_reply is not None:
            blue_health.touch_ok("memory")
            _record_exchange(stripped, mem_reply)
            return mem_reply

        coder_reply = _try_coder_command(stripped, brain.DEFAULT_MODEL)
        if coder_reply is not None:
            blue_health.touch_ok("coder")
            _record_exchange(stripped, coder_reply)
            return coder_reply

        vault_reply = _try_vault_command(stripped, session)
        if vault_reply is not None:
            blue_health.touch_ok("vault")
            _record_exchange(stripped, vault_reply)
            return vault_reply

        yt_reply = _try_youtube_command(stripped, brain.DEFAULT_MODEL)
        if yt_reply is not None:
            blue_health.touch_ok("youtube")
            _record_exchange(stripped, yt_reply)
            return yt_reply

        out: list[str] = []
        direct = _try_direct_vision(line)
        if direct is not None:
            out.append("Understood, sir. Running the vision pipeline.")
            actions = direct
            blue_health.touch_ok("screen")
        else:
            try:
                t0 = time.perf_counter()
                visible, actions = session.respond(line)
                blue_health.record_llm_seconds(time.perf_counter() - t0)
                blue_health.touch_ok("brain")
            except RuntimeError as e:
                err = f"I cannot complete that, sir. {e}"
                blue_health.touch_error("brain", str(e))
                _record_exchange(stripped, err)
                return err
            if visible:
                out.append(visible)

        action_bits: list[str] = []
        for action in actions:
            tool_name = action.get("tool", "?")
            print(
                f"[Action] {tool_name} - "
                f"{json.dumps(action.get('args', {}), ensure_ascii=False)}",
                flush=True,
            )
            try:
                bit = _run_action(action)
                blue_logger.log_action(str(tool_name), str(bit))
                ok = not str(bit).lower().startswith("unknown tool")
                memory.log_task(tool=str(tool_name), success=ok, detail=str(bit))
                action_bits.append(bit)
                blue_health.touch_ok("control")
            except Exception as e:
                blue_logger.log_error(f"action_{tool_name}", e)
                memory.log_task(
                    tool=str(tool_name), success=False, detail=str(e)
                )
                blue_health.touch_error("control", str(e))
                action_bits.append(f"Action failed: {e}")
        if action_bits:
            out.append(" ".join(action_bits))
        reply = "\n".join(out) if out else "Done, sir."
        _record_exchange(stripped, reply)
        return reply
    except Exception as e:
        blue_logger.log_error("handle_user_text", e)
        blue_health.touch_error("brain", str(e))
        msg = (
            "An internal error occurred, sir. It is logged. "
            "Say Blue status for module health."
        )
        _record_exchange(stripped, msg)
        return msg


def main() -> None:
    """Worker entry. Launched directly or via tray_app (BLUE_SKIP_TRAY=1)."""
    blue_logger.get_logger()
    blue_logger.log("Blue main worker starting")

    print("Blue online.", flush=True)

    try:
        import sounddevice as sd

        dev = sd.query_devices(kind="input")
        print(f"[Voice] Input device: {dev.get('name', '?')}", flush=True)
        blue_health.touch_ok("voice")
    except Exception as e:
        print(f"[Voice] Could not query audio input: {e}", flush=True)
        blue_logger.log_error("sounddevice_probe", e)
        blue_health.touch_error("voice", str(e))

    session = brain.BlueSession()
    try:
        memory.init_db()
        blue_health.touch_ok("memory")
    except Exception as e:
        blue_logger.log_error("memory_init", e)
        blue_health.touch_error("memory", str(e))

    try:
        r = vault.ensure_index_current(show_progress=True)
        if r.get("reason") == "vault_missing":
            print(
                f"[Vault] No folder at {vault.vault_root()} — set BLUE_VAULT_ROOT if needed.",
                flush=True,
            )
        elif r.get("ok"):
            print(f"[Vault] index: {r}", flush=True)
        blue_health.touch_ok("vault")
    except Exception as e:
        print(f"[Vault] index error (Obsidian commands may fail): {e}", flush=True)
        blue_logger.log_error("vault_index", e)
        blue_health.touch_error("vault", str(e))

    def on_transcript(text: str) -> str:
        return _handle_user_text(text, session)

    def on_before_shutdown() -> None:
        pairs = list(_SESSION_EXCHANGES)
        if pairs:
            try:
                memory.finalize_session_buffer(
                    pairs, llm_model=brain.DEFAULT_MODEL
                )
            except Exception as e:
                blue_logger.log_error("finalize_session", e)
        blue_logger.log("Blue shutdown")

    def wake_day_briefing() -> str:
        if not memory.should_play_daily_briefing():
            return ""
        text = memory.build_daily_briefing_speech()
        memory.mark_daily_briefing_played()
        return text

    while True:
        try:
            voice.run_interaction_loop(
                process_transcript=on_transcript,
                on_before_shutdown=on_before_shutdown,
                wake_day_briefing=wake_day_briefing,
            )
            return
        except SystemExit:
            raise
        except Exception as e:
            blue_logger.log_error("voice_loop", e)
            blue_health.touch_error("voice", str(e))
            print(
                f"[Blue] Voice loop crashed; restarting in 5 seconds: {e}",
                flush=True,
            )
            time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        sys.exit(e.code if isinstance(e.code, int) else 0)
