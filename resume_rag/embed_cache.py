"""sqlite-backed disk cache for chunk embeddings, keyed by text hash.

Replaces the previous single-JSON-blob cache, which rewrote the whole file
(~14MB) on every flush and evicted entries by arbitrary dict order.
Vectors are stored as raw float32 bytes, so a 1600-chunk corpus costs ~5MB
instead of ~14MB of JSON text.
"""

from __future__ import annotations

import array
import hashlib
import sqlite3
import threading
from pathlib import Path

from . import config

_lock = threading.Lock()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:32]


def _pack(vec: list[float]) -> bytes:
    return array.array("f", vec).tobytes()


def _unpack(blob: bytes) -> list[float]:
    a = array.array("f")
    a.frombytes(blob)
    return list(a)


class EmbedCache:
    """Write-through sqlite cache. `save()` is a no-op kept for API compatibility."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or config.EMBED_CACHE_PATH)
        self._conn: sqlite3.Connection | None = None
        self.open()

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> None:
        config.RAG_HOME.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "  h TEXT PRIMARY KEY,"
            "  dim INTEGER NOT NULL,"
            "  vec BLOB NOT NULL"
            ")"
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    def count(self) -> int:
        if self._conn is None:
            return 0
        cur = self._conn.execute("SELECT COUNT(*) FROM vectors")
        return int(cur.fetchone()[0])

    # -- read / write ------------------------------------------------------

    def get_many(self, texts: list[str]) -> tuple[list[list[float] | None], list[int]]:
        """Return vectors (None on miss) plus the indices that still need embedding."""
        out: list[list[float] | None] = [None] * len(texts)
        if self._conn is None or not texts:
            return out, list(range(len(texts)))

        # Deduplicate identical chunks inside one batch.
        by_hash: dict[str, list[int]] = {}
        for i, t in enumerate(texts):
            by_hash.setdefault(text_hash(t), []).append(i)

        found: dict[str, list[float]] = {}
        uniq = list(by_hash.keys())
        step = 500
        for i in range(0, len(uniq), step):
            batch = uniq[i : i + step]
            q = "SELECT h, vec FROM vectors WHERE h IN (%s)" % ",".join("?" * len(batch))
            for h, blob in self._conn.execute(q, batch):
                found[h] = _unpack(blob)

        missing: list[int] = []
        for h, idxs in by_hash.items():
            vec = found.get(h)
            if vec is None:
                missing.extend(idxs)
            else:
                for i in idxs:
                    out[i] = vec
        missing.sort()
        return out, missing

    def put_many(self, texts: list[str], vectors: list[list[float]]) -> None:
        if self._conn is None:
            return
        with _lock:
            rows = []
            for t, v in zip(texts, vectors):
                if not v:
                    continue
                rows.append((text_hash(t), len(v), _pack(v)))
            if not rows:
                return
            self._conn.executemany(
                "INSERT OR REPLACE INTO vectors (h, dim, vec) VALUES (?, ?, ?)", rows
            )
            self._conn.commit()

    def save(self) -> None:
        """Kept for compatibility — writes are already committed."""
        if self._conn is not None:
            self._conn.commit()

    # -- migration ---------------------------------------------------------

    def migrate_legacy_json(self, paths: list[Path] | None = None) -> int:
        """Import vectors from the old JSON caches. Safe to call repeatedly.

        Only useful when the embedding model is unchanged; a model swap produces
        a different sqlite file, so stale vectors can never leak across spaces.
        """
        import json

        paths = paths or list(config.LEGACY_EMBED_CACHE_PATHS)
        imported = 0
        for p in paths:
            p = Path(p)
            if not p.is_file() or self._conn is None:
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            rows = []
            for h, vec in raw.items():
                if isinstance(vec, list) and vec:
                    rows.append((h, len(vec), _pack([float(x) for x in vec])))
            if rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO vectors (h, dim, vec) VALUES (?, ?, ?)", rows
                )
                self._conn.commit()
                imported += len(rows)
        return imported
