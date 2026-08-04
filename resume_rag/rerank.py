"""Optional local cross-encoder re-ranker + heuristic fallback."""

from __future__ import annotations

import re
from typing import Any

from . import config


class Reranker:
    def __init__(self) -> None:
        self.backend = "none"
        self.device = "cpu"
        self._ce = None
        self._ready = False
        self.last_error = ""

    def setup(self, lazy: bool = False) -> str:
        """Load the cross-encoder. `lazy=True` defers the (slow) load to first use."""
        if not config.USE_CROSS_ENCODER:
            self.backend = "heuristic"
            self._ready = True
            return self.backend
        if lazy:
            self.backend = f"cross_encoder:{config.CROSS_ENCODER_MODEL} (lazy)"
            return self.backend
        return self._load()

    def _load(self) -> str:
        if self._ready:
            return self.backend
        try:
            from sentence_transformers import CrossEncoder

            from .store import resolve_device

            self.device = resolve_device()
            self._ce = CrossEncoder(config.CROSS_ENCODER_MODEL, device=self.device)
            self.backend = f"cross_encoder:{config.CROSS_ENCODER_MODEL}@{self.device}"
        except Exception as exc:
            self.last_error = str(exc)[:200]
            self.backend = "heuristic"
            self._ce = None
        self._ready = True
        return self.backend

    def rerank(self, query: str, items: list[dict], top_k: int = 8) -> list[dict]:
        if not items:
            return []
        if not self._ready:
            self._load()
        if self._ce is not None:
            pairs = []
            for it in items:
                doc = (it.get("document") or "")[:2000]
                pairs.append([query, doc])
            try:
                scores = self._ce.predict(pairs, batch_size=32, show_progress_bar=False)
                for it, s in zip(items, scores):
                    it["rerank_score"] = float(s)
                items = sorted(items, key=lambda x: float(x.get("rerank_score") or 0), reverse=True)
                return items[: max(top_k * 3, top_k)]  # leave room for diversity
            except Exception:
                pass
        # heuristic: keyword overlap + prior rrf
        q_tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
        for it in items:
            doc = (it.get("document") or "").lower()
            overlap = sum(1 for t in q_tokens if t in doc)
            it["rerank_score"] = float(it.get("rrf") or it.get("score") or 0) + 0.05 * overlap
        items = sorted(items, key=lambda x: float(x.get("rerank_score") or 0), reverse=True)
        return items[: max(top_k * 3, top_k)]
