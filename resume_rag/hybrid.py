"""Hybrid retrieval: BM25 sparse + dense Chroma + RRF fusion."""

from __future__ import annotations

import json
import re
from typing import Any

from . import config
from .taxonomy import expand_query, score_taxonomy_overlap


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9+.#_-]{1,}", (text or "").lower())


class BM25Index:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.docs_tokens: list[list[str]] = []
        self.metadatas: list[dict] = []
        self.documents: list[str] = []
        self._bm25 = None
        self._by_person: dict[str, list[int]] = {}
        self._role_folders: list[str] = []

    def build(self, ids: list[str], documents: list[str], metadatas: list[dict]) -> None:
        self.ids = ids
        self.documents = documents
        self.metadatas = metadatas
        self.docs_tokens = [_tokenize(d) for d in documents]
        self._reindex()
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self.docs_tokens) if self.docs_tokens else None
        except ImportError:
            self._bm25 = None

    def _reindex(self) -> None:
        """Build person_id → row lookup and the set of known role folders once."""
        by_person: dict[str, list[int]] = {}
        roles: set[str] = set()
        for i, meta in enumerate(self.metadatas or []):
            meta = meta or {}
            pid = meta.get("person_id")
            if pid:
                by_person.setdefault(pid, []).append(i)
            rf = meta.get("role_folder")
            if rf:
                roles.add(rf)
        self._by_person = by_person
        self._role_folders = sorted(roles)

    def rows_for_person(self, person_id: str) -> list[int]:
        return self._by_person.get(person_id) or []

    @property
    def role_folders(self) -> list[str]:
        return list(self._role_folders)

    def save(self, path=None) -> None:
        path = path or config.BM25_PATH
        config.RAG_HOME.mkdir(parents=True, exist_ok=True)
        payload = {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path=None) -> bool:
        path = path or config.BM25_PATH
        if not path.is_file():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.build(
                payload.get("ids") or [],
                payload.get("documents") or [],
                payload.get("metadatas") or [],
            )
            return True
        except Exception:
            return False

    def search(self, query: str, top_k: int = 40, role_filter: str | None = None) -> list[dict]:
        if not self.ids:
            return []
        q = expand_query(query)
        tokens = _tokenize(q)
        scores: list[float]
        if self._bm25 is not None and tokens:
            scores = list(self._bm25.get_scores(tokens))
        else:
            # fallback term overlap
            qset = set(tokens)
            scores = []
            for doc_toks in self.docs_tokens:
                if not qset:
                    scores.append(0.0)
                else:
                    scores.append(len(qset & set(doc_toks)) / max(len(qset), 1))

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[dict] = []
        for i in ranked:
            if scores[i] <= 0:
                continue
            meta = self.metadatas[i] or {}
            if role_filter and meta.get("role_folder") != role_filter:
                continue
            out.append(
                {
                    "id": self.ids[i],
                    "document": self.documents[i],
                    "metadata": meta,
                    "score": float(scores[i]),
                    "source": "bm25",
                }
            )
            if len(out) >= top_k:
                break
        return out


def resolve_role_folder(role: str | None, known: list[str]) -> tuple[str | None, str]:
    """Map loose user role text onto exactly one known folder name.

    Both retrieval arms must agree on scope, so fuzzy matching happens once here
    instead of substring-matching in BM25 while Chroma does an exact `where`.
    Returns (resolved_or_None, note).
    """
    if not role:
        return None, ""
    r = role.strip()
    if not r or r.lower() in {"all", "*"}:
        return None, ""
    if r in known:
        return r, ""

    low = r.lower()
    exact_ci = [k for k in known if k.lower() == low]
    if exact_ci:
        return exact_ci[0], f"role '{r}' -> '{exact_ci[0]}'"

    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    nr = norm(r)
    contains = [k for k in known if nr and (nr in norm(k) or norm(k) in nr)]
    if len(contains) == 1:
        return contains[0], f"role '{r}' -> '{contains[0]}'"
    if len(contains) > 1:
        return contains[0], f"role '{r}' ambiguous {contains} -> using '{contains[0]}'"

    # token overlap fallback
    rt = set(nr.split())
    best, best_score = None, 0.0
    for k in known:
        kt = set(norm(k).split())
        if not kt or not rt:
            continue
        score = len(rt & kt) / len(rt | kt)
        if score > best_score:
            best, best_score = k, score
    if best and best_score >= 0.34:
        return best, f"role '{r}' -> '{best}'"
    return None, f"role '{r}' matched no folder; searching ALL"


def rrf_fuse(
    result_lists: list[list[dict]],
    k: int = 60,
    top_n: int = 50,
) -> list[dict]:
    """Reciprocal Rank Fusion over lists of {id, ...}."""
    agg: dict[str, dict] = {}
    for results in result_lists:
        for rank, item in enumerate(results):
            cid = item.get("id") or ""
            if not cid:
                continue
            rec = agg.get(cid)
            add = 1.0 / (k + rank + 1)
            if rec is None:
                rec = dict(item)
                rec["rrf"] = add
                rec["sources"] = [item.get("source") or ""]
                agg[cid] = rec
            else:
                rec["rrf"] = float(rec.get("rrf") or 0) + add
                src = item.get("source") or ""
                if src and src not in rec["sources"]:
                    rec["sources"].append(src)
                # keep best raw score field
                if float(item.get("score") or 0) > float(rec.get("score") or 0):
                    rec["score"] = item.get("score")
    fused = sorted(agg.values(), key=lambda x: float(x.get("rrf") or 0), reverse=True)
    return fused[:top_n]


def dense_search(collection, embedder, query: str, top_k: int, role_filter: str | None) -> list[dict]:
    q_emb = embedder.embed_query(expand_query(query))
    kwargs: dict[str, Any] = {
        "query_embeddings": [q_emb],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if role_filter:
        kwargs["where"] = {"role_folder": role_filter}
    res = collection.query(**kwargs)

    out: list[dict] = []
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    for i, cid in enumerate(ids):
        dist = float(dists[i]) if i < len(dists) else 1.0
        out.append(
            {
                "id": cid,
                "document": docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
                "score": 1.0 - dist,
                "source": "dense",
            }
        )
    return out


def diversify_by_person(items: list[dict], max_per_person: int = 2, limit: int = 8) -> list[dict]:
    counts: dict[str, int] = {}
    out: list[dict] = []
    for it in items:
        meta = it.get("metadata") or {}
        pid = meta.get("person_id") or meta.get("email") or meta.get("source_path") or it.get("id")
        c = counts.get(pid, 0)
        if c >= max_per_person:
            continue
        counts[pid] = c + 1
        out.append(it)
        if len(out) >= limit:
            break
    return out


def apply_taxonomy_boost(items: list[dict], query: str) -> list[dict]:
    for it in items:
        meta = it.get("metadata") or {}
        tags = []
        raw = meta.get("tags") or ""
        if isinstance(raw, str) and raw:
            tags = [t for t in raw.split(",") if t]
        elif isinstance(raw, list):
            tags = raw
        boost = score_taxonomy_overlap(query, tags)
        it["rrf"] = float(it.get("rrf") or it.get("score") or 0) + 0.15 * boost
        # contact boost
        if meta.get("email"):
            it["rrf"] = float(it["rrf"]) + 0.02
        # name quality
        name = (meta.get("candidate_name") or "").lower()
        if name and name not in {"unknown", "education", "skills", "objective"}:
            it["rrf"] = float(it["rrf"]) + 0.01
    items.sort(key=lambda x: float(x.get("rrf") or 0), reverse=True)
    return items


def hybrid_retrieve(
    collection,
    embedder,
    bm25: BM25Index,
    query: str,
    *,
    role_filter: str | None = None,
    top_k: int | None = None,
    suppress: dict | None = None,
    demote_suppressed: bool = True,
) -> list[dict]:
    top_k = top_k or config.TOP_K
    # Resolve once so the dense and sparse arms search identical scope.
    role_filter, _note = resolve_role_folder(role_filter, bm25.role_folders)
    dense = dense_search(collection, embedder, query, config.HYBRID_DENSE_K, role_filter)
    sparse = bm25.search(query, top_k=config.HYBRID_SPARSE_K, role_filter=role_filter)
    fused = rrf_fuse([dense, sparse], top_n=config.RERANK_POOL)
    fused = apply_taxonomy_boost(fused, query)

    if demote_suppressed and suppress:
        from .suppress import is_suppressed

        for it in fused:
            email = (it.get("metadata") or {}).get("email") or ""
            if is_suppressed(email, suppress):
                it["rrf"] = float(it.get("rrf") or 0) * 0.5
                it["suppressed"] = True
        fused.sort(key=lambda x: float(x.get("rrf") or 0), reverse=True)

    return fused
