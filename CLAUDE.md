# BLUE v2 — operator & developer manual

Project root: **`E:\agentic blue 2\`**

---

## LM Studio setup (required)

1. Open **LM Studio**.
2. Load **Apriel 1.5 15B Thinker** (or another vision-capable model you prefer).
3. Start the **Local Server** on port **1234** (default OpenAI-compatible API).
4. In the server UI, set **Prompt / format** to **ChatML** and **context length** to **16384** (recommended for memory injection + tool JSON).

No Ollama install or `ollama serve` is used by this codebase.

Environment overrides:

| Variable | Default |
|----------|---------|
| `BLUE_LM_STUDIO_BASE_URL` | `http://127.0.0.1:1234/v1` |
| `OPENAI_API_KEY` | `lm-studio` (placeholder; LM Studio ignores it locally) |
| `BLUE_LM_MODEL` | `apriel-1.5-15b-thinker` — use **`local-model`** if you want whatever is currently loaded |

---

## Section 1 — Core architecture (ASCII)

```
+------------------+     +------------------------+
| LM Studio        |     | brain.py               |
| localhost:1234   |<--->| OpenAI Python client   |
| /v1/chat/...     |     | Chat Completions +     |
+------------------+     | <tool_call> interceptor|
         ^               +-----------+------------+
         |                           |
         | multimodal JPEG           | BLUE_ACTION JSON
         v                           v
+------------------+     +------------------------+
| screen.py        |     | main.py                |
| JPEG base64 ->   |     | voice router +         |
| image_url parts  |     | minimal "graph" / ReAct|
+------------------+     +-----------+------------+
                                     |
                         +-----------+------------+
                         | control.py, memory.py, |
                         | vault.py, coder.py,    |
                         | tools/*.py (sandbox)   |
                         +------------------------+
```

- **Local LLM**: LM Studio serves the same model for **chat** and **vision** (multimodal `image_url`).
- **Router**: `main._handle_user_text` — phrase detection first, then `brain.BlueSession.respond`.
- **Tool sandbox**: Python modules; tools are dispatched from structured `BLUE_ACTION` lines (and normalized `<tool_call>` JSON when models emit it).

---

## Section 2 — Available tool commands

### Vision (`screen.py`)

Uses **OpenAI vision message format**: `data:image/jpeg;base64,...` in `image_url`.

| Intent | BLUE_ACTION tool |
|--------|------------------|
| Describe desktop | `vision_describe` |
| Find / click UI | `vision_find`, `vision_find_click` |
| OCR-style read | `vision_read_text` |
| Wait for UI | `vision_watch`, `vision_wait_click` |

### PC control (`control.py`)

`open_app`, `click`, `type_text`, `screenshot`, `scroll`, `drag`, `hotkey`

### File / knowledge

Memory phrases, Obsidian vault commands, coder build/fix/add — see voice list in earlier polish docs or `main.py` matchers.

---

## Section 3 — AMD GPU optimization (ChatML + 16384 + interceptor)

1. **Context 16384** — reduces silent truncation when system prompt, memory block, and tool JSON stack.
2. **ChatML** — matches how Blue’s system prompt and tool instructions are interpreted in LM Studio.
3. **Manual tool interceptor** — `brain.intercept_tool_markers()` expands `<tool_call>...</tool_call>` into `BLUE_ACTION:` lines (`tool`/`args` or OpenAI `name`/`arguments`).
4. **AMD RX 6800 XT** — pick a GGUF that fits VRAM in LM Studio; monitor **GPU memory** while running vault embeddings + LM Studio together.

---

## Section 4 — Adding new tools

1. Define behavior in **`tools/`** or extend **`control.py`/`screen.py`**.
2. Document the tool and JSON args in **`brain.BLUE_SYSTEM_PROMPT`**.
3. Handle execution in **`main._run_action`**.
4. Log with **`logger.log_action`** / **`logger.log_error`**.

For **LM Studio**-specific formats, keep the interceptor or extend `intercept_tool_markers()`.

---

## Logging & tray

- **`logger.py`** → **`logs/blue_YYYY-MM-DD.log`**
- **`tray_app.py`** spawns **`main.py`** with **`BLUE_SKIP_TRAY=1`**
- **`start_blue.bat`** → `python tray_app.py`

Startup folder: Win+R **`shell:startup`** → shortcut to **`start_blue.bat`** (or run **`install_startup.bat`** once).

---

## Python dependencies

```powershell
cd "E:\agentic blue 2"
pip install -r requirements.txt
```

Key LLM dependency: **`openai`** (configured for LM Studio base URL).

---

## Quick check

```powershell
python -c "from openai import OpenAI; c=OpenAI(base_url='http://127.0.0.1:1234/v1', api_key='lm-studio'); print(c.models.list())"
```

---

*Blue v2: LM Studio only; Ollama removed from code paths.*
