"""Persistent SQLite memory: core facts, session summaries, task log."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "blue_memory.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    conn = connect()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS core_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ended_at TEXT NOT NULL,
                summary TEXT NOT NULL,
                exchanges_json TEXT
            );

            CREATE TABLE IF NOT EXISTS task_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                tool TEXT,
                success INTEGER NOT NULL,
                detail TEXT
            );

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


# --- Core facts ---


def add_core_fact(fact: str) -> None:
    fact = fact.strip()
    if not fact:
        raise ValueError("Empty fact, sir.")
    conn = connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO core_facts (fact, created_at) VALUES (?, ?)",
            (fact, _utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def forget_core_fact_phrase(phrase: str) -> int:
    """Remove facts containing ``phrase`` (case-insensitive). Returns rows deleted."""
    phrase = phrase.strip()
    if not phrase:
        return 0
    conn = connect()
    try:
        cur = conn.execute(
            "DELETE FROM core_facts WHERE lower(fact) LIKE ?",
            (f"%{phrase.lower()}%",),
        )
        conn.commit()
        return cur.rowcount or 0
    finally:
        conn.close()


def list_core_facts() -> list[str]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT fact FROM core_facts ORDER BY id ASC"
        ).fetchall()
        return [r["fact"] for r in rows]
    finally:
        conn.close()


def format_core_facts_for_speech() -> str:
    facts = list_core_facts()
    if not facts:
        return "I have no stored facts about you yet, sir."
    return ". ".join(facts)


# --- Session summaries ---


def save_session_summary(
    summary: str, exchanges: list[tuple[str, str]] | None = None
) -> None:
    conn = connect()
    try:
        ex_json = (
            json.dumps(exchanges, ensure_ascii=False) if exchanges is not None else None
        )
        conn.execute(
            """
            INSERT INTO session_summaries (ended_at, summary, exchanges_json)
            VALUES (?, ?, ?)
            """,
            (_utc_now_iso(), summary.strip(), ex_json),
        )
        conn.commit()
    finally:
        conn.close()


def get_last_session_summary() -> str | None:
    conn = connect()
    try:
        row = conn.execute(
            """
            SELECT summary FROM session_summaries
            ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        return row["summary"] if row else None
    finally:
        conn.close()


def summarize_exchanges_with_llm(
    exchanges: list[tuple[str, str]], model: str
) -> str:
    """Call LM Studio once for a compact session summary."""
    import brain

    if not exchanges:
        return "No exchanges in that session, sir."
    lines = []
    for u, a in exchanges[-20:]:
        lines.append(f"User: {u}\nBlue: {a}")
    blob = "\n\n".join(lines)
    prompt = (
        "Summarize this conversation between the user and Blue in 3–6 short bullet points. "
        "Focus on tasks, decisions, and facts stated. No preamble.\n\n"
        f"{blob}"
    )
    data = brain.chat(
        [{"role": "user", "content": prompt}],
        model=model,
    )
    return (data.get("message") or {}).get("content") or "(Summary unavailable.)"


def finalize_session_buffer(
    exchanges: list[tuple[str, str]],
    *,
    llm_model: str | None = None,
    ollama_model: str | None = None,
) -> None:
    """Persist last session: try LLM summary, else stitched fallback."""
    if not exchanges:
        return
    model = llm_model if llm_model is not None else ollama_model
    if model:
        try:
            summary = summarize_exchanges_with_llm(exchanges, model)
        except Exception:
            summary = _fallback_summary(exchanges)
    else:
        summary = _fallback_summary(exchanges)
    save_session_summary(summary, exchanges=exchanges[-20:])


def _fallback_summary(exchanges: list[tuple[str, str]]) -> str:
    parts = []
    for u, a in exchanges[-20:]:
        parts.append(f"- User: {u[:200]}{'...' if len(u) > 200 else ''}")
        parts.append(f"  Blue: {a[:300]}{'...' if len(a) > 300 else ''}")
    return "\n".join(parts)


# --- Task log ---


def log_task(*, tool: str, success: bool, detail: str) -> None:
    conn = connect()
    try:
        conn.execute(
            """
            INSERT INTO task_log (ts, tool, success, detail)
            VALUES (?, ?, ?, ?)
            """,
            (_utc_now_iso(), tool, 1 if success else 0, detail[:2000]),
        )
        conn.commit()
    finally:
        conn.close()


def recent_tasks(limit: int = 15) -> list[sqlite3.Row]:
    conn = connect()
    try:
        return list(
            conn.execute(
                """
                SELECT ts, tool, success, detail FROM task_log
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        )
    finally:
        conn.close()


def tasks_summary_for_prompt() -> str:
    rows = recent_tasks(12)
    if not rows:
        return ""
    lines = []
    for r in rows:
        st = "ok" if r["success"] else "fail"
        lines.append(f"- [{r['ts']}] {r['tool']} ({st}): {r['detail'][:120]}")
    return "Recent tasks:\n" + "\n".join(lines)


# --- Daily briefing ---


def _meta_get(key: str) -> str | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None
    finally:
        conn.close()


def _meta_set(key: str, value: str) -> None:
    conn = connect()
    try:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        conn.commit()
    finally:
        conn.close()


def should_play_daily_briefing() -> bool:
    today = date.today().isoformat()
    last = _meta_get("last_briefing_date")
    return last != today


def mark_daily_briefing_played() -> None:
    _meta_set("last_briefing_date", date.today().isoformat__)


def build_daily_briefing_speech() -> str:
    today = date.today().strftime("%A %d %B %Y")
    facts = list_core_facts()
    last = get_last_session_summary()
    fact_part = (
        " ".join(facts)
        if facts
        else "No permanent facts on file yet beyond defaults, sir."
    )
    sess = last if last else "No prior session summary is on record yet, sir."
    return (
        f"Good morning sir. Blue online. Here is your briefing for {today}. "
        f"Stored facts: {fact_part} "
        f"Last session: {sess}"
    )


# --- Prompt injection ---


_RE_TASK_KEYS = re.compile(
    r"\b(yesterday|last time|what did you do|task log|tasks?)\b", re.I
)


def build_memory_context(user_message: str) -> str:
    """Text block prepended to the user message for the LLM (and relevance heuristics)."""
    init_db()
    blocks: list[str] = []

    facts = list_core_facts()
    if facts:
        blocks.append(
            "Persistent facts about the user (use when relevant, do not contradict):\n"
            + "\n".join(f"- {f}" for f in facts)
        )

    summ = get_last_session_summary()
    if summ:
        blocks.append(f"Summary of the previous session:\n{summ}")

    if _RE_TASK_KEYS.search(user_message):
        ts = tasks_summary_for_prompt()
        if ts:
            blocks.append(ts)

    if not blocks:
        return ""

    return (
        "[Memory from Blue's database — treat as ground truth about the user and recent work]\n"
        + "\n\n".join(blocks)
    )


def prepend_memory(user_message: str) -> str:
    ctx = build_memory_context(user_message)
    if not ctx:
        return user_message
    return f"{ctx}\n\n---\nCurrent user message:\n{user_message}"


init_db()
