"""Chroma + local embeddings (CPU MiniLM or GPU BGE/etc.) with disk cache."""

from __future__ import annotations

from typing import Any

from . import config
from .embed_cache import EmbedCache


def resolve_device() -> str:
    pref = config.EMBED_DEVICE
    if pref in {"cpu", "cuda"}:
        if pref == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
            return "cpu"
        return "cpu"
    # auto
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class Embedder:
    def __init__(self) -> None:
        self.backend = "unknown"
        self.device = "cpu"
        self._st = None
        self._dim: int | None = None
        self._q_prefix, self._d_prefix = config.embed_prefixes()
        self.cache = EmbedCache(config.EMBED_CACHE_PATH)

    def setup(self) -> str:
        try:
            from sentence_transformers import SentenceTransformer

            self.device = resolve_device()
            self._st = SentenceTransformer(config.ST_EMBED_MODEL, device=self.device)
            self.backend = f"sentence_transformers:{config.ST_EMBED_MODEL}@{self.device}"
            probe = self._encode_raw(["ping"], is_query=False)
            self._dim = len(probe[0])
            return self.backend
        except Exception as exc:
            raise RuntimeError(
                "Local embeddings require sentence-transformers (+ torch). "
                f"Model={config.ST_EMBED_MODEL} device={config.EMBED_DEVICE}. ({exc})"
            ) from exc

    def _encode_raw(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        assert self._st is not None
        prefix = self._q_prefix if is_query else self._d_prefix
        payload = [prefix + t for t in texts] if prefix else texts
        batch = config.EMBED_BATCH_SIZE if self.device == "cuda" else min(64, config.EMBED_BATCH_SIZE)
        arr = self._st.encode(
            payload,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch,
        )
        return [v.tolist() for v in arr]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Document embeddings (ingest / chunk store)."""
        if not texts:
            return []
        if self._st is None:
            raise RuntimeError("Embedder not set up")

        # cache key includes prefix role via separate cache file per model
        cached, missing_idx = self.cache.get_many(texts)
        if missing_idx:
            to_enc = [texts[i] for i in missing_idx]
            new_vecs = self._encode_raw(to_enc, is_query=False)
            self.cache.put_many(to_enc, new_vecs)
            for i, v in zip(missing_idx, new_vecs):
                cached[i] = v
        return [v if v is not None else [] for v in cached]

    def embed_query(self, question: str) -> list[float]:
        if self._st is None:
            raise RuntimeError("Embedder not set up")
        # queries use query prefix; still cache under "q:" key in texts
        key = "q::" + question
        cached, missing = self.cache.get_many([key])
        if missing:
            vec = self._encode_raw([question], is_query=True)[0]
            self.cache.put_many([key], [vec])
            return vec
        return cached[0] or self._encode_raw([question], is_query=True)[0]

    def flush_cache(self) -> None:
        self.cache.save()


def get_collection(reset: bool = False):
    import chromadb
    from chromadb.config import Settings

    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    if reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embed_model": config.ST_EMBED_MODEL,
        },
    )


def delete_by_source_path(collection, source_path: str) -> None:
    try:
        collection.delete(where={"source_path": source_path})
    except Exception:
        pass


def upsert_chunks(
    collection,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> None:
    batch = 64
    for i in range(0, len(ids), batch):
        collection.upsert(
            ids=ids[i : i + batch],
            documents=documents[i : i + batch],
            metadatas=metadatas[i : i + batch],
            embeddings=embeddings[i : i + batch],
        )


def query_collection(
    collection,
    embedder: Embedder,
    question: str,
    top_k: int | None = None,
    where: dict | None = None,
):
    """Legacy dense-only query (kept for compatibility)."""
    top_k = top_k or config.TOP_K
    q_emb = embedder.embed_query(question)
    kwargs: dict[str, Any] = {
        "query_embeddings": [q_emb],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where
    return collection.query(**kwargs)
