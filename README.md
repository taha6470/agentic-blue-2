# agentic blue 2

Second iteration of the local desktop assistant (“BLUE”) with voice, memory, and tool modules.

## What it does

- Runs against an OpenAI-compatible local LLM endpoint
- Modules for voice, memory, screen/control, and automation
- Designed to be run locally (no keys required if your local server doesn’t need them)

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Repo hygiene

This repo intentionally ignores local-only folders like virtualenvs, logs, screenshots, and any `.db` files via `.gitignore`.

