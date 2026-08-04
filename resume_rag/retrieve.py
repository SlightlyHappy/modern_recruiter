"""High-level retrieve → rerank → diversify pipeline."""

from __future__ import annotations

import re

from . import config
from .hybrid import BM25Index, diversify_by_person, hybrid_retrieve
from .rerank import Reranker


def items_to_context(items: list[dict]) -> tuple[str, list[str]]:
    blocks: list[str] = []
    citations: list[str] = []
    for i, it in enumerate(items, 1):
        meta = it.get("metadata") or {}
        score = it.get("rerank_score", it.get("rrf", it.get("score")))
        role_tag = meta.get("context_role") or ""
        cite = (
            f"{meta.get('candidate_name') or 'Unknown'} · "
            f"{meta.get('filename')} · "
            f"{meta.get('role_folder')}"
        )
        if role_tag:
            cite = f"[{role_tag}] " + cite
        if score is not None:
            try:
                cite += f" · score={float(score):.3f}"
            except Exception:
                pass
        if it.get("suppressed") or meta.get("suppressed") in (True, "1", 1, "true"):
            cite += " · SUPPRESSED"
        citations.append(cite)
        header = "PRIMARY CANDIDATE EVIDENCE" if role_tag == "PRIMARY" else (
            "ALTERNATIVE CANDIDATE" if role_tag == "ALTERNATIVE" else f"Source {i}"
        )
        blocks.append(
            f"### {header}: {cite}\n"
            f"person_id: {meta.get('person_id') or 'n/a'}\n"
            f"Email: {meta.get('email') or 'n/a'} | Phone: {meta.get('phone') or 'n/a'}\n"
            f"Tags: {meta.get('tags') or ''}\n\n"
            f"{it.get('document') or ''}\n"
        )
    return "\n---\n".join(blocks), citations


def retrieve_pipeline(
    collection,
    embedder,
    bm25: BM25Index,
    reranker: Reranker,
    query: str,
    *,
    role_filter: str | None = None,
    top_k: int | None = None,
    suppress: dict | None = None,
    max_per_person: int | None = None,
) -> list[dict]:
    top_k = top_k or config.TOP_K
    max_per_person = max_per_person if max_per_person is not None else config.MAX_CHUNKS_PER_PERSON
    fused = hybrid_retrieve(
        collection,
        embedder,
        bm25,
        query,
        role_filter=role_filter,
        top_k=top_k,
        suppress=suppress,
    )
    ranked = reranker.rerank(query, fused, top_k=top_k)
    return diversify_by_person(ranked, max_per_person=max_per_person, limit=top_k)


def _chunks_for_person_ids(
    bm25: BM25Index,
    person_ids: list[str],
    *,
    chunks_per_person: int = 3,
    query: str = "",
) -> list[dict]:
    """Pull BM25 docs for given person_ids (prefer query-overlapping chunks).

    Uses the index's person_id → row map, so cost scales with the requested
    people rather than with the whole corpus.
    """
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", (query or "").lower())) if query else set()
    picked: list[dict] = []

    for pid in person_ids:
        rows: list[tuple[float, dict]] = []
        for i in bm25.rows_for_person(pid):
            meta = (bm25.metadatas[i] or {}) if i < len(bm25.metadatas) else {}
            doc = bm25.documents[i] if i < len(bm25.documents) else ""
            overlap = sum(1 for t in q_tokens if t in (doc or "").lower()) if q_tokens else 0
            # slight boost for earlier chunks
            idx = int(meta.get("chunk_index") or 0)
            score = float(overlap) * 2.0 + max(0, 3 - idx) * 0.1
            rows.append(
                (
                    score,
                    {
                        "id": bm25.ids[i],
                        "document": doc,
                        "metadata": meta,
                        "score": score,
                        "rrf": 2.0 + score,
                        "source": "person_lock",
                    },
                )
            )
        rows.sort(key=lambda x: -x[0])
        picked.extend(it for _, it in rows[:chunks_per_person])
    return picked


def pack_people_evidence(
    collection,
    embedder,
    bm25: BM25Index,
    reranker: Reranker,
    person_ids: list[str],
    query: str,
    *,
    chunks_per_person: int = 2,
) -> list[dict]:
    """For compare mode: pull evidence for specific person_ids."""
    if not person_ids:
        return []
    primary = _chunks_for_person_ids(
        bm25, person_ids, chunks_per_person=chunks_per_person, query=query
    )
    if primary:
        return primary
    # fallback: hybrid then filter
    fused = hybrid_retrieve(
        collection,
        embedder,
        bm25,
        query or "experience skills",
        role_filter=None,
        top_k=8,
        suppress=None,
    )
    want = set(person_ids)
    pool = reranker.rerank(query or "background", fused, top_k=40)
    picked: list[dict] = []
    counts: dict[str, int] = {}
    for it in pool:
        meta = it.get("metadata") or {}
        pid = meta.get("person_id")
        if pid not in want:
            continue
        c = counts.get(pid, 0)
        if c >= chunks_per_person:
            continue
        counts[pid] = c + 1
        picked.append(it)
    return picked


def retrieve_person_first(
    collection,
    embedder,
    bm25: BM25Index,
    reranker: Reranker,
    query: str,
    primary_person_ids: list[str],
    *,
    role_filter: str | None = None,
    top_k: int | None = None,
    suppress: dict | None = None,
    primary_chunks: int = 4,
    alt_slots: int = 4,
) -> list[dict]:
    """
    Lock evidence on named people first, then add diversified alternatives
    for 'who instead' recommendations.
    """
    top_k = top_k or config.TOP_K
    primary = _chunks_for_person_ids(
        bm25,
        primary_person_ids,
        chunks_per_person=max(2, primary_chunks // max(len(primary_person_ids), 1)),
        query=query,
    )
    # Mark primary in metadata copy for context labeling
    for it in primary:
        meta = dict(it.get("metadata") or {})
        meta["context_role"] = "PRIMARY"
        it["metadata"] = meta

    alts = retrieve_pipeline(
        collection,
        embedder,
        bm25,
        reranker,
        query,
        role_filter=role_filter,
        top_k=max(top_k, alt_slots + 2),
        suppress=suppress,
        max_per_person=1,
    )
    primary_set = set(primary_person_ids)
    alt_out: list[dict] = []
    for it in alts:
        pid = (it.get("metadata") or {}).get("person_id")
        if pid in primary_set:
            continue
        meta = dict(it.get("metadata") or {})
        meta["context_role"] = "ALTERNATIVE"
        it = dict(it)
        it["metadata"] = meta
        alt_out.append(it)
        if len(alt_out) >= alt_slots:
            break

    # Primary evidence is never truncated; alternatives fill the remaining budget.
    budget = max(top_k, len(primary) + alt_slots)
    return (primary + alt_out)[:budget]
