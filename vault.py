"""Obsidian vault semantic index: local embeddings (DirectML), ChromaDB, no whole-vault loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

VAULT_ROOT = Path(
    os.environ.get("BLUE_VAULT_ROOT", str(Path.home() / "ObsidianVault"))
).expanduser()

INDEX_ROOT = Path(
    os.environ.get("BLUE_VAULT_INDEX", str(Path(__file__).resolve().parent / "vault_index"))
).resolve()

MANIFEST_PATH = INDEX_ROOT / "file_manifest.json"
COLLECTION_NAME = "vault_md"
CHUNK = int(os.environ.get("BLUE_VAULT_CHUNK_CHARS", "900"))
_CHUNK_OVERLAP = int(os.environ.get("BLUE_VAULT_CHUNK_OVERLAP", "120"))

SKIP_DIR_NAMES = frozenset({".obsidian", ".trash", ".git"})

_EMBED_MODEL_ID = os.environ.get(
    "BLUE_VAULT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

_client = None
_collection = None
_model = None


def vault_root() -> Path:
    return VAULT_ROOT


def index_root() -> Path:
    return INDEX_ROOT


def _device_for_encode() -> str | Any:
    if os.environ.get("BLUE_VAULT_CPU", "").lower() in ("1", "true", "yes"):
        return "cpu"
    try:
        import torch_directml

        return torch_directml.device()
    except Exception:
        return "cpu"


def _get_model():
    global _model
    if _model is None:
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "PyTorch is required for Obsidian indexing (sentence-transformers). "
                "Install `torch-directml` for AMD GPU or `torch` for CPU, sir."
            ) from e
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(_EMBED_MODEL_ID, device=_device_for_encode())
    return _model


def _get_collection():
    global _client, _collection
    if _collection is None:
        import chromadb

        INDEX_ROOT.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(INDEX_ROOT))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def iter_markdown_files(root: Path) -> Iterator[Path]:
    if not root.is_dir():
        return
    for p in root.rglob("*.md"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in p.parts):
            continue
        yield p


def _rel_key(path: Path) -> str:
    return str(path.relative_to(VAULT_ROOT)).replace("\\", "/")


def _path_fingerprint(p: Path) -> dict[str, float | int]:
    st = p.stat()
    return {"mtime": st.st_mtime, "size": st.st_size}


def _load_manifest() -> dict[str, dict[str, float | int]]:
    if not MANIFEST_PATH.is_file():
        return {"files": {}}
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) and "files" in data else {"files": {}}


def _save_manifest(files: dict[str, dict[str, float | int]]) -> None:
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"files": files}, f, indent=0)
    tmp.replace(MANIFEST_PATH)


def _note_title_from_text(text: str, fallback_stem: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            return re.sub(r"^#+\s*", "", s).strip() or fallback_stem
    return fallback_stem


def _chunk_text(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 <= CHUNK:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf.strip())
            if len(p) <= CHUNK:
                buf = p
            else:
                start = 0
                while start < len(p):
                    end = min(start + CHUNK, len(p))
                    chunks.append(p[start:end].strip())
                    start = end - _CHUNK_OVERLAP if end < len(p) else end
                buf = ""
        while len(buf) > CHUNK:
            chunks.append(buf[:CHUNK].strip())
            buf = buf[CHUNK - _CHUNK_OVERLAP :].strip()
    if buf:
        chunks.append(buf.strip())
    return [c for c in chunks if c]


def _hash_id(rel: str, idx: int) -> str:
    h = hashlib.sha256(f"{rel}:{idx}".encode("utf-8")).hexdigest()[:32]
    return f"{h}"


def _delete_source_chunks(collection, rel: str) -> None:
    try:
        collection.delete(where={"source": {"$eq": rel}})
    except Exception:
        pass


def _read_note_safe(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@dataclass
class VaultHit:
    title: str
    source: str
    excerpt: str
    distance: float


def _encode_batch(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    import numpy as np

    embs = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embs.astype(np.float32).tolist()


def index_markdown_file(rel: str) -> int:
    """Delete old chunks for rel; embed and insert current file. Returns chunk count."""
    path = VAULT_ROOT / rel.replace("/", os.sep)
    if not path.is_file():
        return 0
    collection = _get_collection()
    _delete_source_chunks(collection, rel)
    text = _read_note_safe(path)
    title = _note_title_from_text(text, path.stem)
    chunks = _chunk_text(text)
    if not chunks:
        return 0
    ids: list[str] = []
    metas: list[dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        ids.append(_hash_id(rel, i))
        metas.append({"source": rel, "title": title, "chunk_idx": str(i)})
    embeddings = _encode_batch(chunks)
    collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metas)
    return len(chunks)


def full_reindex(*, show_progress: bool = True) -> dict[str, int]:
    """Index every .md file; replaces manifest. Returns counts."""
    if not VAULT_ROOT.is_dir():
        raise FileNotFoundError(
            f"Vault not found at {VAULT_ROOT}, sir. Set BLUE_VAULT_ROOT or create the folder."
        )
    from tqdm import tqdm

    collection = _get_collection()
    # fresh collection data
    try:
        all_ids = collection.get()["ids"]
        if all_ids:
            collection.delete(ids=all_ids)
    except Exception:
        pass

    files: dict[str, dict[str, float | int]] = {}
    paths = sorted(iter_markdown_files(VAULT_ROOT), key=lambda p: str(p))
    if not paths:
        _save_manifest({})
        return {"files": 0, "chunks": 0}

    iterator: Iterable[Path] = paths
    if show_progress:
        iterator = tqdm(paths, desc="Indexing vault (.md)", unit="file")

    total_chunks = 0
    batch_docs: list[str] = []
    batch_meta: list[dict[str, Any]] = []
    batch_ids: list[str] = []

    def flush_batch() -> None:
        nonlocal total_chunks, batch_docs, batch_meta, batch_ids
        if not batch_docs:
            return
        embs = _encode_batch(batch_docs)
        collection.add(
            ids=batch_ids, embeddings=embs, documents=batch_docs, metadatas=batch_meta
        )
        total_chunks += len(batch_docs)
        batch_docs, batch_meta, batch_ids = [], [], []

    for path in iterator:
        rel = _rel_key(path)
        files[rel] = _path_fingerprint(path)
        text = _read_note_safe(path)
        title = _note_title_from_text(text, path.stem)
        chunks = _chunk_text(text)
        for i, chunk in enumerate(chunks):
            batch_docs.append(chunk)
            batch_meta.append(
                {"source": rel, "title": title, "chunk_idx": str(i)}
            )
            batch_ids.append(_hash_id(rel, i))
            if len(batch_docs) >= 48:
                flush_batch()
    flush_batch()

    _save_manifest(files)
    return {"files": len(files), "chunks": total_chunks}


def ensure_index_current(*, show_progress: bool = True) -> dict[str, Any]:
    """
    On startup: if manifest missing or any .md mtime/size changed, update index.
    Never loads file contents of unchanged files into memory beyond stat().
    """
    if not VAULT_ROOT.is_dir():
        return {"ok": False, "reason": "vault_missing"}

    if os.environ.get("BLUE_VAULT_SKIP_INDEX", "").lower() in ("1", "true", "yes"):
        return {"ok": True, "skipped": True}

    manifest = _load_manifest()
    old_map: dict[str, dict[str, float | int]] = dict(manifest.get("files") or {})

    current: dict[str, dict[str, float | int]] = {}
    for p in iter_markdown_files(VAULT_ROOT):
        current[_rel_key(p)] = _path_fingerprint(p)

    if not current:
        if old_map:
            collection = _get_collection()
            try:
                all_ids = collection.get()["ids"]
                if all_ids:
                    collection.delete(ids=all_ids)
            except Exception:
                pass
        _save_manifest({})
        return {"ok": True, "empty_vault": True}

    to_add_or_update: list[str] = []
    for rel, fp in current.items():
        prev = old_map.get(rel)
        if prev != fp:
            to_add_or_update.append(rel)

    removed = [rel for rel in old_map if rel not in current]

    if not old_map and current:
        stats = full_reindex(show_progress=show_progress)
        return {"ok": True, "full": True, **stats}

    if not to_add_or_update and not removed and old_map:
        return {"ok": True, "unchanged": True}

    from tqdm import tqdm

    collection = _get_collection()
    for rel in tqdm(removed, desc="Removing stale notes", disable=not show_progress):
        _delete_source_chunks(collection, rel)
        old_map.pop(rel, None)

    iterator: Iterable[str] = to_add_or_update
    if show_progress and to_add_or_update:
        iterator = tqdm(to_add_or_update, desc="Updating changed notes", unit="file")

    chunks_total = 0
    for rel in iterator:
        chunks_total += index_markdown_file(rel)
        old_map[rel] = current[rel]

    _save_manifest(old_map)
    return {
        "ok": True,
        "updated_files": len(to_add_or_update),
        "removed_files": len(removed),
        "chunks_written": chunks_total,
    }


def search_notes(query: str, *, max_notes: int = 3, chunks_per_query: int = 20) -> list[VaultHit]:
    """Top ``max_notes`` distinct notes by semantic match; excerpts only (no full files)."""
    if not VAULT_ROOT.is_dir():
        raise FileNotFoundError(f"Vault not found at {VAULT_ROOT}, sir.")
    ensure_index_current(show_progress=False)
    collection = _get_collection()
    if collection.count() == 0:
        return []

    q_emb = _encode_batch([query.strip()])[0]
    n_fetch = min(chunks_per_query, max(8, max_notes * 8))
    raw = collection.query(
        query_embeddings=[q_emb],
        n_results=n_fetch,
        include=["documents", "distances", "metadatas"],
    )
    ids0 = raw.get("ids") or []
    if not ids0 or not ids0[0]:
        return []
    docs = (raw.get("documents") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]

    best_by_source: dict[str, tuple[float, str, str, str]] = {}
    for doc, dist, meta in zip(docs, dists, metas):
        if not meta:
            continue
        src = str(meta.get("source") or "")
        title = str(meta.get("title") or Path(src).stem)
        if not src:
            continue
        d = float(dist) if dist is not None else 1.0
        prev = best_by_source.get(src)
        if prev is None or d < prev[0]:
            ex = (doc or "").strip().replace("\n", " ")
            if len(ex) > 520:
                ex = ex[:520] + "..."
            best_by_source[src] = (d, title, src, ex)

    ranked = sorted(best_by_source.values(), key=lambda x: x[0])
    out: list[VaultHit] = []
    for d, title, src, ex in ranked[:max_notes]:
        out.append(VaultHit(title=title, source=src, excerpt=ex, distance=d))
    return out


def format_hits_for_prompt(hits: list[VaultHit]) -> str:
    if not hits:
        return ""
    lines = ["Relevant Obsidian notes (excerpts only; cite by title):", ""]
    for i, h in enumerate(hits, start=1):
        lines.append(f"{i}. **{h.title}** (`{h.source}`)")
        lines.append(f"   Excerpt: {h.excerpt}")
        lines.append("")
    return "\n".join(lines).strip()


def _blue_notes_dir() -> Path:
    d = VAULT_ROOT / "BlueNotes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def create_note(body: str) -> Path:
    if not VAULT_ROOT.is_dir():
        raise FileNotFoundError(f"Vault not found at {VAULT_ROOT}, sir.")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H-%M-%S UTC")
    path = _blue_notes_dir() / f"Blue note {ts}.md"
    path.write_text(body.strip() + "\n", encoding="utf-8")
    rel = _rel_key(path)
    index_markdown_file(rel)
    man = _load_manifest()
    files = dict(man.get("files") or {})
    files[rel] = _path_fingerprint(path)
    _save_manifest(files)
    return path


def _list_all_note_paths() -> list[Path]:
    return sorted(iter_markdown_files(VAULT_ROOT), key=lambda p: str(p).lower())


def resolve_note_by_fragment(fragment: str) -> Path | None:
    f_low = fragment.strip().lower()
    if not f_low:
        return None
    paths = _list_all_note_paths()
    for p in paths:
        if p.stem.lower() == f_low:
            return p
    best: Path | None = None
    best_score = 0
    for p in paths:
        stem = p.stem.lower()
        rel = _rel_key(p).lower()
        if f_low in stem or f_low in rel:
            score = len(stem) if f_low in stem else len(rel)
            if best is None or score < best_score:
                best, best_score = p, score
    return best


def append_to_note(fragment: str, content: str) -> Path:
    if not VAULT_ROOT.is_dir():
        raise FileNotFoundError(f"Vault not found at {VAULT_ROOT}, sir.")
    path = resolve_note_by_fragment(fragment)
    if path is None:
        raise FileNotFoundError(
            f"No note matched {fragment!r}, sir. Try a clearer title fragment."
        )
    block = content.strip()
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n\n")
        f.write(block)
        f.write("\n")
    rel = _rel_key(path)
    index_markdown_file(rel)
    man = _load_manifest()
    files = dict(man.get("files") or {})
    files[rel] = _path_fingerprint(path)
    _save_manifest(files)
    return path
