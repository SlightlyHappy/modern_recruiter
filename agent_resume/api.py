"""
Structured tool implementations for agents (no Rich UI).

Every function returns a JSON-serializable dict.

Design notes:
- Retrieval tools return evidence, never verdicts. The calling agent writes the
  judgement; these tools only decide what evidence it is allowed to see.
- Payloads are trimmed: the ingest-time header block is stripped from returned
  text because the same fields are already present as structured metadata.
- Anything that has been decided before comes back annotated with that history,
  so agents stop relitigating settled candidates.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from .runtime import get_runtime, reload_light

# Header injected into each chunk at ingest; redundant with metadata on the way out.
_HEADER_RE = re.compile(
    r"^\s*(?:\[(?:Role folder|File|Candidate|person_id|Email|Phone|Tags)[^\]]*\]\s*)+\n?",
    re.MULTILINE,
)

SNIPPET_CHARS = 320


def _strip_header(text: str) -> str:
    return _HEADER_RE.sub("", text or "", count=1).strip()


def _serialize_item(it: dict, *, full_text: bool = False) -> dict:
    meta = it.get("metadata") or {}
    body = _strip_header(it.get("document") or "")
    out = {
        "id": it.get("id"),
        "snippet": body[:SNIPPET_CHARS],
        "score": it.get("rerank_score", it.get("rrf", it.get("score"))),
        "source": it.get("source"),
        "context_role": meta.get("context_role"),
        "person_id": meta.get("person_id"),
        "name": meta.get("candidate_name"),
        "email": meta.get("email"),
        "phone": meta.get("phone"),
        "role_folder": meta.get("role_folder"),
        "filename": meta.get("filename"),
        "tags": meta.get("tags"),
        "suppressed": bool(it.get("suppressed"))
        or meta.get("suppressed") in (True, "1", 1, "true"),
        "citation": (
            f"{meta.get('candidate_name') or 'Unknown'} · "
            f"{meta.get('filename')} · {meta.get('role_folder')}"
        ),
    }
    if full_text:
        out["text"] = body
    return out


def _person_public(p: dict, *, mandate_id: str = "") -> dict:
    from resume_rag import memory

    pid = p.get("person_id") or ""
    out = {
        "person_id": pid,
        "name": p.get("name"),
        "emails": p.get("emails"),
        "phones": p.get("phones"),
        "roles": p.get("roles"),
        "tags": p.get("tags"),
        "features": p.get("features") or {},
        "suppressed": p.get("suppressed"),
        "suppress_reasons": p.get("suppress_reasons"),
        "files": p.get("files"),
    }
    hist = memory.summarize_history(pid, mandate_id or None) if pid else ""
    if hist:
        out["prior_decision"] = hist
    return out


def _annotate_history(results: list[dict], mandate_id: str = "") -> list[dict]:
    from resume_rag import memory

    latest = memory.latest_decision_map(mandate_id or None)
    if not latest:
        return results
    for r in results:
        d = latest.get(r.get("person_id") or "")
        if d:
            r["prior_decision"] = {
                "verdict": d.get("verdict"),
                "reason": d.get("reason"),
                "ts": d.get("ts"),
                "mandate_id": d.get("mandate_id"),
            }
    return results


def _resolve_mandate(mandate: str | None, mandate_id: str | None) -> dict | None:
    from resume_rag import mandates as M

    ref = mandate_id or mandate
    return M.resolve(ref) if ref else None


# ---------------------------------------------------------------------------
# Status / corpus
# ---------------------------------------------------------------------------


def resume_status() -> dict[str, Any]:
    rt = get_runtime()
    cfg = rt["config"]
    stats = (rt["persons"].get("stats") or {})
    report = {}
    if cfg.LAST_INGEST_REPORT.is_file():
        try:
            import json

            report = json.loads(cfg.LAST_INGEST_REPORT.read_text(encoding="utf-8"))
        except Exception:
            pass
    from resume_rag import memory
    from resume_rag import mandates as M
    from resume_rag.extract import discover_role_folders
    from resume_rag.store import resolve_device

    people = (rt["persons"].get("persons") or {})
    with_feats = sum(1 for p in people.values() if (p.get("features") or {}).get("seniority"))

    return {
        "ok": True,
        "tool": "resume_status",
        "resumes_root": str(cfg.RESUMES_ROOT),
        "ai_root": str(cfg.AI_ROOT),
        "rag_home": str(cfg.RAG_HOME),
        "embed_model": cfg.ST_EMBED_MODEL,
        "embed_backend": rt["embed_backend"],
        "embed_device_pref": cfg.EMBED_DEVICE,
        "embed_device_active": resolve_device(),
        "chunks": rt["collection"].count(),
        "bm25_docs": len(rt["bm25"].ids),
        "people": stats.get("people"),
        "with_email": stats.get("with_email"),
        "with_features": with_feats,
        "suppress": (rt["suppress"] or {}).get("count"),
        "last_ingest": report.get("finished_at"),
        "folders": [f.name for f in discover_role_folders()],
        "reranker": rt["reranker"].backend,
        "memory": memory.stats(),
        "mandates": [
            {"mandate_id": m["mandate_id"], "title": m["title"], "status": m.get("status")}
            for m in M.list_all()
        ],
        "ts": datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def resume_search(
    query: str,
    *,
    role: str | None = None,
    top_k: int = 8,
    mode: str = "search",
    mandate_id: str | None = None,
    full_text: bool = False,
    exclude_suppressed: bool = False,
) -> dict[str, Any]:
    """Hybrid retrieve. mode=search|candid|shortlist affects diversity only; no LLM."""
    from resume_rag.hybrid import resolve_role_folder
    from resume_rag.recruiter import resolve_people_from_question
    from resume_rag.retrieve import retrieve_person_first, retrieve_pipeline

    rt = get_runtime()
    resolved_role, role_note = resolve_role_folder(role, rt["bm25"].role_folders)
    primary = resolve_people_from_question(query, rt["persons"], limit=3)
    pids = [p["person_id"] for p in primary if p.get("person_id")]
    max_per = 1 if mode in {"shortlist", "candid"} else 2

    if pids and mode in {"search", "candid"}:
        items = retrieve_person_first(
            rt["collection"],
            rt["embedder"],
            rt["bm25"],
            rt["reranker"],
            query,
            pids,
            role_filter=resolved_role,
            top_k=top_k,
            suppress=rt["suppress"],
            primary_chunks=4,
            alt_slots=4 if mode == "candid" else 2,
        )
    else:
        items = retrieve_pipeline(
            rt["collection"],
            rt["embedder"],
            rt["bm25"],
            rt["reranker"],
            query,
            role_filter=resolved_role,
            top_k=top_k,
            suppress=rt["suppress"],
            max_per_person=max_per,
        )

    results = [_serialize_item(it, full_text=full_text) for it in items]
    if exclude_suppressed:
        results = [r for r in results if not r.get("suppressed")]
    results = _annotate_history(results, mandate_id or "")

    return {
        "ok": True,
        "tool": "resume_search",
        "query": query,
        "role_filter": resolved_role,
        "role_note": role_note,
        "mode": mode,
        "mandate_id": mandate_id,
        "primary_people": [_person_public(p, mandate_id=mandate_id or "") for p in primary],
        "results": results,
        "result_count": len(results),
        "instruction_for_agent": (
            "Use ONLY these results as evidence. Cite citation fields. "
            "Do not invent emails. SUPPRESSED = already contacted/blocklisted. "
            "prior_decision means this person was already judged — confirm or overturn it "
            "explicitly, never silently repeat it. features.* are heuristic hints, not "
            "candidate claims; resume text wins if they disagree."
        ),
    }


def resume_candid(
    query: str,
    *,
    person: str | None = None,
    mandate: str | None = None,
    mandate_id: str | None = None,
    role: str | None = None,
    top_k: int = 8,
    full_text: bool = True,
) -> dict[str, Any]:
    """Evidence pack for a candid fit call (agent writes the verdict)."""
    from resume_rag import mandates as M

    rec = _resolve_mandate(mandate, mandate_id)
    mandate_text = M.to_query(rec) if rec else (mandate or "")

    q = query
    if person and person.lower() not in query.lower():
        q = f"{person}: {query}"
    if mandate_text and mandate_text.lower() not in q.lower():
        q = f"{q} | mandate: {mandate_text}"

    pack = resume_search(
        q,
        role=role or (rec or {}).get("role_folder"),
        top_k=top_k,
        mode="candid",
        mandate_id=(rec or {}).get("mandate_id") or mandate_id,
        full_text=full_text,
    )
    pack["tool"] = "resume_candid"
    pack["person_hint"] = person
    pack["mandate"] = rec or ({"title": mandate} if mandate else None)

    if rec:
        pack["mandate_block"] = M.to_prompt_block(rec)
        pack["must_have_coverage"] = _coverage_for_results(pack, rec)

    pack["instruction_for_agent"] = (
        "You are an all-round candid recruiter. "
        "Lead with VERDICT YES/NO/MAYBE for the primary person vs the mandate. "
        "Use only results[].text and primary_people. Then KILL reasons, ONLY IF niche, "
        "ALTERNATIVES from results marked ALTERNATIVE or other people, OUTREACH status. "
        "A missing must_have caps the verdict at MAYBE unless other evidence clearly covers it. "
        "No protected-class attacks; critique fit only. "
        "After deciding, call resume_decide to persist the verdict."
    )
    return pack


def _coverage_for_results(pack: dict, rec: dict) -> dict[str, Any]:
    """Lexical must-have coverage per person, over each person's FULL indexed text.

    Scanning only the retrieved chunks understates coverage: a person can miss a
    must-have purely because the matching sentence lived in a chunk that didn't
    make this call's top-k, not because it's actually absent from their resume.
    """
    from resume_rag.features import must_have_coverage

    must = rec.get("must_have") or []
    if not must:
        return {}

    rt = get_runtime()
    bm25 = rt["bm25"]
    names: dict[str, str] = {}
    pids: list[str] = []
    for r in pack.get("results") or []:
        pid = r.get("person_id") or ""
        if pid and pid not in names:
            pids.append(pid)
            names[pid] = r.get("name") or ""

    out = {}
    for pid in pids:
        rows = bm25.rows_for_person(pid)
        full_text = "\n".join(bm25.documents[i] for i in rows) if rows else ""
        if not full_text:
            # Fallback for people not in bm25 rows_for_person (shouldn't happen,
            # but never silently drop coverage for someone we retrieved).
            full_text = "\n".join(
                r.get("text") or r.get("snippet") or ""
                for r in (pack.get("results") or [])
                if r.get("person_id") == pid
            )
        cov = must_have_coverage(full_text, must)
        out[pid] = {"name": names.get(pid), **cov}
    return out


def resume_shortlist(
    mandate: str | None = None,
    *,
    mandate_id: str | None = None,
    role: str | None = None,
    top_k: int = 10,
    exclude_suppressed: bool = False,
    exclude_decided: bool = False,
    min_years: int | None = None,
    seniority: str | None = None,
) -> dict[str, Any]:
    """Evidence for an ADVANCE/HOLD/PASS shortlist against a mandate.

    Deterministic filters (years, seniority, prior decisions) are applied before
    the agent sees anything, so the model spends its budget on judgement calls
    rather than on filtering it can't do reliably.
    """
    from resume_rag import mandates as M
    from resume_rag import memory

    rec = _resolve_mandate(mandate, mandate_id)
    query = M.to_query(rec) if rec else (mandate or "")
    if not query:
        return {"ok": False, "tool": "resume_shortlist", "error": "mandate_or_mandate_id_required"}

    pack = resume_search(
        query,
        role=role or (rec or {}).get("role_folder"),
        top_k=max(top_k * 2, 16),
        mode="shortlist",
        mandate_id=(rec or {}).get("mandate_id") or mandate_id,
        full_text=True,
    )

    rt = get_runtime()
    people = rt["persons"].get("persons") or {}
    results = pack["results"]
    filtered_out: list[dict] = []

    if exclude_suppressed:
        keep = []
        for r in results:
            (filtered_out if r.get("suppressed") else keep).append(
                {**r, "filter_reason": "suppressed"} if r.get("suppressed") else r
            )
        results = keep

    if exclude_decided:
        decided = memory.decided_person_ids(mandate_id=(rec or {}).get("mandate_id") or mandate_id)
        keep = []
        for r in results:
            if r.get("person_id") in decided:
                filtered_out.append({**r, "filter_reason": "already_decided"})
            else:
                keep.append(r)
        results = keep

    if min_years is not None or seniority:
        from resume_rag.features import _SENIORITY_RANK

        want_rank = _SENIORITY_RANK.get((seniority or "").lower(), 0)
        keep = []
        for r in results:
            f = (people.get(r.get("person_id") or "") or {}).get("features") or {}
            yrs = f.get("years_experience")
            rank = f.get("seniority_rank") or 0
            if min_years is not None and yrs is not None and yrs < min_years:
                # Only hard-filter on a years figure the candidate actually stated.
                # Date-span inference underestimates badly on PDF-extracted resumes
                # (corpus median 4y vs 12y for stated), so filtering on it would
                # silently discard senior people. Those pass through flagged instead.
                if f.get("years_source") == "stated":
                    filtered_out.append({**r, "filter_reason": f"years<{min_years} (stated)"})
                    continue
                r = {
                    **r,
                    "years_note": (
                        f"{yrs}y is inferred from date ranges, not stated; "
                        f"below min_years={min_years} but kept — verify from the text"
                    ),
                }
            if want_rank and rank and rank < want_rank:
                filtered_out.append({**r, "filter_reason": f"seniority<{seniority}"})
                continue
            keep.append(r)
        results = keep

    results = results[:top_k]
    pack["results"] = results
    pack["result_count"] = len(results)
    pack["filtered_out"] = filtered_out[:20]
    pack["filters"] = {
        "exclude_suppressed": exclude_suppressed,
        "exclude_decided": exclude_decided,
        "min_years": min_years,
        "seniority": seniority,
    }
    pack["tool"] = "resume_shortlist"
    pack["mandate"] = rec or ({"title": mandate} if mandate else None)
    if rec:
        pack["mandate_block"] = M.to_prompt_block(rec)
        pack["must_have_coverage"] = _coverage_for_results(pack, rec)
    pack["instruction_for_agent"] = (
        "Build an ADVANCE/HOLD/PASS shortlist from results (distinct people). "
        "Sort ADVANCE first. Be willing to PASS weak fits. Cite every person. "
        "Candidates in filtered_out were removed deterministically — do not resurrect them "
        "without saying why. years_experience is heuristic and skews low; if a resume's text "
        "contradicts it, trust the text and say so. Persist each call with resume_decide."
    )
    return pack


def resume_contacts(query: str, limit: int = 20) -> dict[str, Any]:
    from resume_rag.persons import search_persons

    rt = get_runtime()
    hits = search_persons(rt["persons"], query, limit=limit)
    return {
        "ok": True,
        "tool": "resume_contacts",
        "query": query,
        "matches": [_person_public(p) for p in hits],
        "count": len(hits),
    }


def resume_person(query: str, evidence_chunks: int = 4, mandate_id: str | None = None) -> dict[str, Any]:
    from resume_rag import memory
    from resume_rag.recruiter import resolve_people_from_question
    from resume_rag.retrieve import pack_people_evidence

    rt = get_runtime()
    people = resolve_people_from_question(query, rt["persons"], limit=1)
    if not people:
        from resume_rag.persons import search_persons

        people = search_persons(rt["persons"], query, limit=1)
    if not people:
        return {"ok": False, "tool": "resume_person", "error": "person_not_found", "query": query}
    p = people[0]
    items = pack_people_evidence(
        rt["collection"],
        rt["embedder"],
        rt["bm25"],
        rt["reranker"],
        [p["person_id"]],
        query,
        chunks_per_person=evidence_chunks,
    )
    return {
        "ok": True,
        "tool": "resume_person",
        "person": {**_person_public(p, mandate_id=mandate_id or ""), "snippets": p.get("snippets")},
        "history": memory.history_for(p["person_id"], mandate_id or None),
        "evidence": [_serialize_item(it, full_text=True) for it in items],
    }


def resume_coverage(role: str | None = None) -> dict[str, Any]:
    from resume_rag.persons import coverage_report

    rt = get_runtime()
    text = coverage_report(rt["persons"], role)
    people = list((rt["persons"].get("persons") or {}).values())
    if role:
        people = [
            p for p in people if any(role.lower() in r.lower() for r in (p.get("roles") or []))
        ]
    yrs = [
        (p.get("features") or {}).get("years_experience")
        for p in people
        if (p.get("features") or {}).get("years_experience") is not None
    ]
    sen: dict[str, int] = {}
    for p in people:
        s = (p.get("features") or {}).get("seniority")
        if s:
            sen[s] = sen.get(s, 0) + 1
    return {
        "ok": True,
        "tool": "resume_coverage",
        "role_filter": role,
        "report_text": text,
        "stats": (rt["persons"].get("stats") or {}),
        "experience": {
            "n_with_years": len(yrs),
            "median_years": sorted(yrs)[len(yrs) // 2] if yrs else None,
            "max_years": max(yrs) if yrs else None,
        },
        "seniority_mix": dict(sorted(sen.items(), key=lambda x: -x[1])),
    }


def resume_explain(query: str, person: str, role: str | None = None) -> dict[str, Any]:
    """Why did this person rank where they did? Per-arm contributions."""
    from resume_rag.hybrid import (
        dense_search,
        resolve_role_folder,
        rrf_fuse,
        apply_taxonomy_boost,
    )
    from resume_rag.persons import search_persons
    from resume_rag import config as cfg

    rt = get_runtime()
    hits = search_persons(rt["persons"], person, limit=1)
    if not hits:
        return {"ok": False, "tool": "resume_explain", "error": "person_not_found", "person": person}
    pid = hits[0]["person_id"]
    resolved_role, note = resolve_role_folder(role, rt["bm25"].role_folders)

    dense = dense_search(rt["collection"], rt["embedder"], query, cfg.HYBRID_DENSE_K, resolved_role)
    sparse = rt["bm25"].search(query, top_k=cfg.HYBRID_SPARSE_K, role_filter=resolved_role)
    dense_rank = {d["id"]: i + 1 for i, d in enumerate(dense)}
    sparse_rank = {s["id"]: i + 1 for i, s in enumerate(sparse)}

    fused = apply_taxonomy_boost(rrf_fuse([dense, sparse], top_n=cfg.RERANK_POOL), query)
    fused_rank = {f["id"]: i + 1 for i, f in enumerate(fused)}
    reranked = rt["reranker"].rerank(query, list(fused), top_k=cfg.TOP_K)
    rr_rank = {r["id"]: i + 1 for i, r in enumerate(reranked)}

    rows = []
    for it in fused:
        if (it.get("metadata") or {}).get("person_id") != pid:
            continue
        cid = it.get("id")
        rows.append(
            {
                "chunk_id": cid,
                "filename": (it.get("metadata") or {}).get("filename"),
                "dense_rank": dense_rank.get(cid),
                "bm25_rank": sparse_rank.get(cid),
                "fused_rank": fused_rank.get(cid),
                "rerank_rank": rr_rank.get(cid),
                "rrf": it.get("rrf"),
                "matched_arms": it.get("sources"),
                "snippet": _strip_header(it.get("document") or "")[:200],
            }
        )
    return {
        "ok": True,
        "tool": "resume_explain",
        "query": query,
        "person": hits[0].get("name"),
        "person_id": pid,
        "role_filter": resolved_role,
        "role_note": note,
        "in_candidate_pool": bool(rows),
        "chunks": sorted(rows, key=lambda r: r.get("fused_rank") or 9999),
        "note": (
            "dense_rank/bm25_rank are per-arm positions before fusion; null there means that "
            "arm did not retrieve the chunk at all. rerank_rank is null when the cross-encoder "
            "dropped the chunk out of its kept slice, not when it failed to see it. "
            "An empty chunks list means the person never entered the candidate pool."
        ),
    }


# ---------------------------------------------------------------------------
# Memory (write side)
# ---------------------------------------------------------------------------


def _resolve_person_ref(ref: str) -> dict | None:
    """Accept a person_id, an email, or a name."""
    rt = get_runtime()
    people = rt["persons"].get("persons") or {}
    if ref in people:
        return people[ref]
    if "@" in ref:
        key = f"email:{ref.strip().lower()}"
        if key in people:
            return people[key]
    from resume_rag.persons import search_persons

    hits = search_persons(rt["persons"], ref, limit=1)
    return hits[0] if hits else None


def resume_decide(
    person: str,
    verdict: str,
    *,
    reason: str = "",
    mandate_id: str = "",
    actor: str = "agent",
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    """Persist a hiring decision so future sessions inherit it."""
    from resume_rag import memory

    p = _resolve_person_ref(person)
    if not p:
        return {"ok": False, "tool": "resume_decide", "error": "person_not_found", "person": person}
    try:
        row = memory.record_decision(
            person_id=p["person_id"],
            person_name=p.get("name") or "",
            verdict=verdict,
            reason=reason,
            mandate_id=mandate_id,
            actor=actor,
            evidence=evidence or [],
        )
    except ValueError as exc:
        return {"ok": False, "tool": "resume_decide", "error": str(exc)}
    return {"ok": True, "tool": "resume_decide", "decision": row}


def resume_note(person: str, text: str, *, actor: str = "agent", tags: list[str] | None = None) -> dict[str, Any]:
    from resume_rag import memory

    p = _resolve_person_ref(person)
    if not p:
        return {"ok": False, "tool": "resume_note", "error": "person_not_found", "person": person}
    try:
        row = memory.record_note(
            person_id=p["person_id"], person_name=p.get("name") or "", text=text, actor=actor, tags=tags
        )
    except ValueError as exc:
        return {"ok": False, "tool": "resume_note", "error": str(exc)}
    return {"ok": True, "tool": "resume_note", "note": row}


def resume_history(person: str, mandate_id: str = "") -> dict[str, Any]:
    from resume_rag import memory

    p = _resolve_person_ref(person)
    if not p:
        return {"ok": False, "tool": "resume_history", "error": "person_not_found", "person": person}
    return {
        "ok": True,
        "tool": "resume_history",
        "person": _person_public(p, mandate_id=mandate_id),
        "history": memory.history_for(p["person_id"], mandate_id or None),
    }


def resume_suppress_add(email: str, reason: str = "manual") -> dict[str, Any]:
    """Add an email to the local blocklist (takes effect after reload)."""
    from resume_rag import memory

    try:
        res = memory.add_local_block(email, reason)
    except ValueError as exc:
        return {"ok": False, "tool": "resume_suppress_add", "error": str(exc)}
    reload_light()
    return {"ok": True, "tool": "resume_suppress_add", **res}


# ---------------------------------------------------------------------------
# Mandates
# ---------------------------------------------------------------------------


def mandate_upsert(
    title: str,
    *,
    mandate_id: str = "",
    role_folder: str = "",
    description: str = "",
    must_have: list[str] | None = None,
    nice_have: list[str] | None = None,
    seniority: str = "",
    location: str = "",
    scorecard_id: str = "",
    status: str = "open",
) -> dict[str, Any]:
    from resume_rag import mandates as M

    try:
        rec = M.upsert(
            title=title,
            mandate_id=mandate_id,
            role_folder=role_folder,
            description=description,
            must_have=must_have,
            nice_have=nice_have,
            seniority=seniority,
            location=location,
            scorecard_id=scorecard_id,
            status=status,
        )
    except ValueError as exc:
        return {"ok": False, "tool": "mandate_upsert", "error": str(exc)}
    return {"ok": True, "tool": "mandate_upsert", "mandate": rec}


def mandate_list(status: str = "") -> dict[str, Any]:
    from resume_rag import mandates as M

    return {
        "ok": True,
        "tool": "mandate_list",
        "mandates": M.list_all(status or None),
    }


def mandate_get(mandate_id: str) -> dict[str, Any]:
    from resume_rag import mandates as M

    rec = M.resolve(mandate_id)
    if not rec:
        return {"ok": False, "tool": "mandate_get", "error": "mandate_not_found", "mandate_id": mandate_id}
    return {"ok": True, "tool": "mandate_get", "mandate": rec, "prompt_block": M.to_prompt_block(rec)}


def mandate_from_jd(jd_text: str, *, title: str = "", role_folder: str = "", save: bool = True) -> dict[str, Any]:
    """Parse a pasted JD into a mandate, optionally saving it."""
    from resume_rag import mandates as M

    try:
        parsed = M.parse_jd(jd_text, title=title)
    except ValueError as exc:
        return {"ok": False, "tool": "mandate_from_jd", "error": str(exc)}
    parsed["role_folder"] = role_folder
    rec = M.upsert(**parsed) if save else parsed
    return {
        "ok": True,
        "tool": "mandate_from_jd",
        "saved": save,
        "mandate": rec,
        "instruction_for_agent": (
            "Parsing is lexical and conservative. Review must_have/nice_have — if the JD "
            "implies criteria that were not bulleted, call mandate_upsert with corrected "
            "lists before shortlisting."
        ),
    }


def resume_scorecards() -> dict[str, Any]:
    from resume_rag.recruiter import list_scorecards

    return {"ok": True, "tool": "resume_scorecards", "scorecards": list_scorecards()}


# ---------------------------------------------------------------------------
# Ingest (async)
# ---------------------------------------------------------------------------


def resume_ingest(*, reset: bool = False, folder: str | None = None, wait: bool = False) -> dict[str, Any]:
    """Start indexing as a background job. Poll with resume_ingest_status."""
    from . import jobs

    job = jobs.start_ingest(reset=reset, folder=folder)
    if not wait:
        return {
            "ok": True,
            "tool": "resume_ingest",
            "started": True,
            **job,
            "instruction_for_agent": (
                "Ingest runs in the background. Poll resume_ingest_status with this job_id; "
                "do not assume the index changed until state is 'done'."
            ),
        }

    import time

    for _ in range(600):
        st = jobs.status(job["job_id"])
        if st.get("state") in {"done", "failed"}:
            reload_light()
            return {"ok": st.get("state") == "done", "tool": "resume_ingest", **st}
        time.sleep(1.0)
    return {"ok": False, "tool": "resume_ingest", "error": "timeout_waiting", **jobs.status(job["job_id"])}


def resume_ingest_status(job_id: str = "") -> dict[str, Any]:
    from . import jobs

    if not job_id:
        return {"ok": True, "tool": "resume_ingest_status", "jobs": jobs.list_jobs()}
    st = jobs.status(job_id)
    if st.get("state") in {"done", "failed"}:
        reload_light()
    st["tool"] = "resume_ingest_status"
    return st


# ---------------------------------------------------------------------------
# Tool specs + dispatch
# ---------------------------------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "resume_status",
        "description": "Index health, embed model/device, people/chunk counts, memory + mandates.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "resume_search",
        "description": "Hybrid resume search. Returns evidence chunks + citations + prior decisions. No LLM.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "role": {"type": "string", "description": "Role folder filter (fuzzy-resolved)"},
                "top_k": {"type": "integer", "default": 8},
                "mode": {"type": "string", "enum": ["search", "candid", "shortlist"], "default": "search"},
                "mandate_id": {"type": "string"},
                "full_text": {"type": "boolean", "default": False},
                "exclude_suppressed": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "resume_candid",
        "description": "Evidence pack for a candid YES/NO/MAYBE fit call. Agent writes the verdict.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "person": {"type": "string"},
                "mandate": {"type": "string"},
                "mandate_id": {"type": "string"},
                "role": {"type": "string"},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "resume_shortlist",
        "description": "Evidence for ADVANCE/HOLD/PASS shortlist, with deterministic pre-filters.",
        "parameters": {
            "type": "object",
            "properties": {
                "mandate": {"type": "string"},
                "mandate_id": {"type": "string"},
                "role": {"type": "string"},
                "top_k": {"type": "integer", "default": 10},
                "exclude_suppressed": {"type": "boolean", "default": False},
                "exclude_decided": {"type": "boolean", "default": False},
                "min_years": {"type": "integer"},
                "seniority": {
                    "type": "string",
                    "enum": ["junior", "mid", "senior", "lead", "head", "exec"],
                },
            },
        },
    },
    {
        "name": "resume_contacts",
        "description": "Lookup people by name/email fragment from the person store.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 20}},
            "required": ["query"],
        },
    },
    {
        "name": "resume_person",
        "description": "One person card + locked evidence + full decision history.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "evidence_chunks": {"type": "integer", "default": 4},
                "mandate_id": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "resume_coverage",
        "description": "Corpus coverage stats (people, email %, seniority mix, experience).",
        "parameters": {"type": "object", "properties": {"role": {"type": "string"}}},
    },
    {
        "name": "resume_explain",
        "description": "Why a person ranked where they did: per-arm (dense/BM25/fusion/rerank) positions.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "person": {"type": "string"},
                "role": {"type": "string"},
            },
            "required": ["query", "person"],
        },
    },
    {
        "name": "resume_decide",
        "description": "Persist a hiring verdict (ADVANCE/HOLD/PASS/YES/NO/MAYBE/HIRED/REJECTED/CONTACTED).",
        "parameters": {
            "type": "object",
            "properties": {
                "person": {"type": "string", "description": "person_id, email, or name"},
                "verdict": {"type": "string"},
                "reason": {"type": "string"},
                "mandate_id": {"type": "string"},
                "actor": {"type": "string", "default": "agent"},
                "evidence": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["person", "verdict"],
        },
    },
    {
        "name": "resume_note",
        "description": "Attach a free-text note to a person (call outcomes, salary asks, context).",
        "parameters": {
            "type": "object",
            "properties": {
                "person": {"type": "string"},
                "text": {"type": "string"},
                "actor": {"type": "string", "default": "agent"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["person", "text"],
        },
    },
    {
        "name": "resume_history",
        "description": "All prior decisions and notes for a person.",
        "parameters": {
            "type": "object",
            "properties": {"person": {"type": "string"}, "mandate_id": {"type": "string"}},
            "required": ["person"],
        },
    },
    {
        "name": "resume_suppress_add",
        "description": "Add an email to the local blocklist so it stops surfacing as fresh outreach.",
        "parameters": {
            "type": "object",
            "properties": {"email": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["email"],
        },
    },
    {
        "name": "mandate_upsert",
        "description": "Create/update a saved mandate (JD) so shortlists are reproducible.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "mandate_id": {"type": "string"},
                "role_folder": {"type": "string"},
                "description": {"type": "string"},
                "must_have": {"type": "array", "items": {"type": "string"}},
                "nice_have": {"type": "array", "items": {"type": "string"}},
                "seniority": {"type": "string"},
                "location": {"type": "string"},
                "scorecard_id": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "closed", "paused"]},
            },
            "required": ["title"],
        },
    },
    {
        "name": "mandate_list",
        "description": "List saved mandates.",
        "parameters": {"type": "object", "properties": {"status": {"type": "string"}}},
    },
    {
        "name": "mandate_get",
        "description": "Fetch one mandate plus its LLM prompt block.",
        "parameters": {
            "type": "object",
            "properties": {"mandate_id": {"type": "string"}},
            "required": ["mandate_id"],
        },
    },
    {
        "name": "mandate_from_jd",
        "description": "Parse a pasted job description into a structured mandate.",
        "parameters": {
            "type": "object",
            "properties": {
                "jd_text": {"type": "string"},
                "title": {"type": "string"},
                "role_folder": {"type": "string"},
                "save": {"type": "boolean", "default": True},
            },
            "required": ["jd_text"],
        },
    },
    {
        "name": "resume_scorecards",
        "description": "List built-in scoring rubrics agents should score against.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "resume_ingest",
        "description": "Index new/changed PDFs in the background. Returns a job_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "reset": {"type": "boolean", "default": False},
                "folder": {"type": "string"},
                "wait": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "resume_ingest_status",
        "description": "Poll an ingest job (omit job_id to list recent jobs).",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}},
    },
]


def _i(v, default):
    try:
        return int(v) if v is not None else default
    except Exception:
        return default


def dispatch(name: str, arguments: dict | None = None) -> dict[str, Any]:
    a = arguments or {}
    try:
        if name == "resume_status":
            return resume_status()
        if name == "resume_search":
            return resume_search(
                a["query"],
                role=a.get("role"),
                top_k=_i(a.get("top_k"), 8),
                mode=a.get("mode") or "search",
                mandate_id=a.get("mandate_id"),
                full_text=bool(a.get("full_text")),
                exclude_suppressed=bool(a.get("exclude_suppressed")),
            )
        if name == "resume_candid":
            return resume_candid(
                a.get("query") or a.get("mandate") or "",
                person=a.get("person"),
                mandate=a.get("mandate"),
                mandate_id=a.get("mandate_id"),
                role=a.get("role"),
                top_k=_i(a.get("top_k"), 8),
            )
        if name == "resume_shortlist":
            return resume_shortlist(
                a.get("mandate"),
                mandate_id=a.get("mandate_id"),
                role=a.get("role"),
                top_k=_i(a.get("top_k"), 10),
                exclude_suppressed=bool(a.get("exclude_suppressed")),
                exclude_decided=bool(a.get("exclude_decided")),
                min_years=_i(a.get("min_years"), None),
                seniority=a.get("seniority"),
            )
        if name == "resume_contacts":
            return resume_contacts(a["query"], limit=_i(a.get("limit"), 20))
        if name == "resume_person":
            return resume_person(
                a["query"],
                evidence_chunks=_i(a.get("evidence_chunks"), 4),
                mandate_id=a.get("mandate_id"),
            )
        if name == "resume_coverage":
            return resume_coverage(role=a.get("role"))
        if name == "resume_explain":
            return resume_explain(a["query"], a["person"], role=a.get("role"))
        if name == "resume_decide":
            return resume_decide(
                a["person"],
                a["verdict"],
                reason=a.get("reason") or "",
                mandate_id=a.get("mandate_id") or "",
                actor=a.get("actor") or "agent",
                evidence=a.get("evidence"),
            )
        if name == "resume_note":
            return resume_note(
                a["person"], a["text"], actor=a.get("actor") or "agent", tags=a.get("tags")
            )
        if name == "resume_history":
            return resume_history(a["person"], mandate_id=a.get("mandate_id") or "")
        if name == "resume_suppress_add":
            return resume_suppress_add(a["email"], reason=a.get("reason") or "manual")
        if name == "mandate_upsert":
            return mandate_upsert(
                a["title"],
                mandate_id=a.get("mandate_id") or "",
                role_folder=a.get("role_folder") or "",
                description=a.get("description") or "",
                must_have=a.get("must_have"),
                nice_have=a.get("nice_have"),
                seniority=a.get("seniority") or "",
                location=a.get("location") or "",
                scorecard_id=a.get("scorecard_id") or "",
                status=a.get("status") or "open",
            )
        if name == "mandate_list":
            return mandate_list(status=a.get("status") or "")
        if name == "mandate_get":
            return mandate_get(a["mandate_id"])
        if name == "mandate_from_jd":
            return mandate_from_jd(
                a["jd_text"],
                title=a.get("title") or "",
                role_folder=a.get("role_folder") or "",
                save=a.get("save", True),
            )
        if name == "resume_scorecards":
            return resume_scorecards()
        if name == "resume_ingest":
            return resume_ingest(
                reset=bool(a.get("reset")), folder=a.get("folder"), wait=bool(a.get("wait"))
            )
        if name == "resume_ingest_status":
            return resume_ingest_status(a.get("job_id") or "")
    except KeyError as exc:
        return {"ok": False, "error": f"missing_required_arg:{exc}", "tool": name}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{exc}", "tool": name}
    return {"ok": False, "error": f"unknown_tool:{name}"}
