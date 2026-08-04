"""Shared lazy runtime: load index once per process for tool calls."""

from __future__ import annotations

import threading
from typing import Any

_STATE: dict[str, Any] = {}
_lock = threading.Lock()


def get_runtime(force: bool = False) -> dict[str, Any]:
    if _STATE and not force:
        return _STATE

    with _lock:
        if _STATE and not force:
            return _STATE

        from resume_rag import config
        from resume_rag.extract import load_contacts_from_csvs
        from resume_rag.hybrid import BM25Index
        from resume_rag.persons import load_persons
        from resume_rag.rerank import Reranker
        from resume_rag.store import Embedder, get_collection
        from resume_rag.suppress import load_suppress
        import json

        embedder = Embedder()
        backend = embedder.setup()
        collection = get_collection(reset=False)
        bm25 = BM25Index()
        if not bm25.load():
            from resume_rag.ingest import rebuild_bm25_from_collection

            bm25 = rebuild_bm25_from_collection(collection)
        reranker = Reranker()
        # Deferred: the cross-encoder costs seconds to load and most tool calls
        # in a session never need it. First rerank() triggers the real load.
        reranker.setup(lazy=True)
        persons = load_persons()
        suppress = load_suppress()
        contacts = None
        if config.CONTACTS_PATH.is_file():
            try:
                contacts = json.loads(config.CONTACTS_PATH.read_text(encoding="utf-8"))
            except Exception:
                contacts = None
        if not contacts:
            contacts = load_contacts_from_csvs()

        _STATE.clear()
        _STATE.update(
            {
                "embedder": embedder,
                "collection": collection,
                "bm25": bm25,
                "reranker": reranker,
                "persons": persons,
                "suppress": suppress,
                "contacts": contacts,
                "embed_backend": backend,
                "config": config,
            }
        )
        return _STATE


def reload() -> dict[str, Any]:
    _STATE.clear()
    return get_runtime(force=True)


def reload_light() -> dict[str, Any]:
    """Refresh only the cheap on-disk stores (after a write or an ingest).

    Avoids re-loading the embedder and cross-encoder, which dominate startup.
    """
    if not _STATE:
        return get_runtime()
    from resume_rag.persons import load_persons
    from resume_rag.suppress import load_suppress

    _STATE["persons"] = load_persons()
    _STATE["suppress"] = load_suppress()
    return _STATE
