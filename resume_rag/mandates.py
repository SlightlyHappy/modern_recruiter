"""Mandate (JD) objects — the unit of work for shortlisting.

Free-text mandates are re-typed slightly differently every session, so results
are neither reproducible nor comparable week over week. A mandate is a saved
object: role folder, must-haves, nice-to-haves, seniority, and a bound
scorecard. Both the human CLI and agent tools resolve against the same record.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from typing import Any

from . import config

_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return s[:48] or "mandate"


def _empty() -> dict:
    return {"mandates": {}, "updated_at": None}


def load() -> dict:
    if config.MANDATES_PATH.is_file():
        try:
            data = json.loads(config.MANDATES_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "mandates" in data:
                return data
        except Exception:
            pass
    return _empty()


def save(store: dict) -> None:
    with _lock:
        config.RAG_HOME.mkdir(parents=True, exist_ok=True)
        store["updated_at"] = _now()
        config.MANDATES_PATH.write_text(
            json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def upsert(
    *,
    title: str,
    mandate_id: str = "",
    role_folder: str = "",
    description: str = "",
    must_have: list[str] | None = None,
    nice_have: list[str] | None = None,
    seniority: str = "",
    location: str = "",
    scorecard_id: str = "",
    status: str = "open",
) -> dict:
    """Create or update a mandate. Returns the stored record."""
    if not (title or "").strip():
        raise ValueError("title required")
    store = load()
    mid = (mandate_id or _slug(title)).strip()
    prev = (store.get("mandates") or {}).get(mid) or {}
    rec = {
        "mandate_id": mid,
        "title": title.strip(),
        "role_folder": role_folder or prev.get("role_folder") or "",
        "description": description or prev.get("description") or "",
        "must_have": must_have if must_have is not None else (prev.get("must_have") or []),
        "nice_have": nice_have if nice_have is not None else (prev.get("nice_have") or []),
        "seniority": seniority or prev.get("seniority") or "",
        "location": location or prev.get("location") or "",
        "scorecard_id": scorecard_id or prev.get("scorecard_id") or "",
        "status": status or prev.get("status") or "open",
        "created_at": prev.get("created_at") or _now(),
        "updated_at": _now(),
    }
    store.setdefault("mandates", {})[mid] = rec
    save(store)
    return rec


def get(mandate_id: str) -> dict | None:
    return (load().get("mandates") or {}).get(mandate_id)


def resolve(ref: str) -> dict | None:
    """Look up by id, then by exact title, then by loose title match."""
    if not ref:
        return None
    store = load().get("mandates") or {}
    if ref in store:
        return store[ref]
    low = ref.strip().lower()
    for rec in store.values():
        if (rec.get("title") or "").lower() == low:
            return rec
    slug = _slug(ref)
    if slug in store:
        return store[slug]
    for rec in store.values():
        t = (rec.get("title") or "").lower()
        if low and (low in t or t in low):
            return rec
    return None


def list_all(status: str | None = None) -> list[dict]:
    recs = list((load().get("mandates") or {}).values())
    if status:
        recs = [r for r in recs if (r.get("status") or "") == status]
    return sorted(recs, key=lambda r: r.get("updated_at") or "", reverse=True)


def delete(mandate_id: str) -> bool:
    store = load()
    if mandate_id in (store.get("mandates") or {}):
        del store["mandates"][mandate_id]
        save(store)
        return True
    return False


def to_query(rec: dict) -> str:
    """Flatten a mandate into retrieval query text."""
    if not rec:
        return ""
    parts = [rec.get("title") or "", rec.get("description") or ""]
    parts += list(rec.get("must_have") or [])
    parts += list(rec.get("nice_have") or [])
    if rec.get("seniority"):
        parts.append(rec["seniority"])
    if rec.get("location"):
        parts.append(rec["location"])
    return " ".join(p for p in parts if p).strip()


def to_prompt_block(rec: dict) -> str:
    """Render a mandate for the LLM so scoring is against explicit criteria."""
    if not rec:
        return ""
    lines = [f"MANDATE: {rec.get('title')} (id={rec.get('mandate_id')})"]
    if rec.get("role_folder"):
        lines.append(f"Role folder: {rec['role_folder']}")
    if rec.get("seniority"):
        lines.append(f"Seniority: {rec['seniority']}")
    if rec.get("location"):
        lines.append(f"Location: {rec['location']}")
    if rec.get("description"):
        lines.append(f"Description: {rec['description']}")
    if rec.get("must_have"):
        lines.append("MUST HAVE (a miss here caps the verdict at MAYBE):")
        lines += [f"  - {m}" for m in rec["must_have"]]
    if rec.get("nice_have"):
        lines.append("NICE TO HAVE:")
        lines += [f"  - {m}" for m in rec["nice_have"]]
    return "\n".join(lines)


def parse_jd(jd_text: str, title: str = "") -> dict[str, Any]:
    """Best-effort structuring of a pasted JD into mandate fields.

    Deliberately conservative: it extracts what is clearly labelled and leaves
    the rest to the caller (an LLM, or the user) rather than inventing criteria.
    """
    text = (jd_text or "").strip()
    if not text:
        raise ValueError("jd_text required")

    lines = [ln.strip() for ln in text.splitlines()]
    guess_title = title.strip()
    if not guess_title:
        for ln in lines[:12]:
            if 3 < len(ln) < 90 and not ln.lower().startswith(("about", "we are", "company")):
                guess_title = ln.strip(" :-–—#*")
                break
    guess_title = guess_title or "Untitled mandate"

    must: list[str] = []
    nice: list[str] = []
    bucket = None
    must_hdr = re.compile(
        r"(?i)\b(must[- ]have|requirements?|required|qualifications?|you (will )?need|essential)\b"
    )
    nice_hdr = re.compile(r"(?i)\b(nice[- ]to[- ]have|preferred|bonus|good to have|desirable|plus)\b")
    bullet = re.compile(r"^\s*(?:[-*•·▪]|\d+[.)])\s+(.{3,200})$")

    for ln in lines:
        if not ln:
            continue
        if must_hdr.search(ln) and len(ln) < 120:
            bucket = "must"
            continue
        if nice_hdr.search(ln) and len(ln) < 120:
            bucket = "nice"
            continue
        m = bullet.match(ln)
        if m and bucket:
            item = m.group(1).strip(" .;")
            (must if bucket == "must" else nice).append(item)

    seniority = ""
    for pat, label in [
        (r"(?i)\b(head of|director|vp|chief|c-level|coo|cto|ceo)\b", "leadership"),
        (r"(?i)\b(lead|principal|staff|manager)\b", "lead"),
        (r"(?i)\b(senior|sr\.)\b", "senior"),
        (r"(?i)\b(junior|jr\.|entry[- ]level|fresher|graduate|intern)\b", "junior"),
    ]:
        if re.search(pat, text):
            seniority = label
            break

    return {
        "title": guess_title,
        "description": text[:2000],
        "must_have": must[:12],
        "nice_have": nice[:12],
        "seniority": seniority,
    }
