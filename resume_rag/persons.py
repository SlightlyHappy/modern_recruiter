"""Person-centric store: cards built at ingest."""

from __future__ import annotations

import json
from typing import Any

from . import config


def empty_store() -> dict:
    return {"persons": {}, "updated_at": None, "stats": {}}


def load_persons() -> dict:
    if config.PERSONS_PATH.is_file():
        try:
            return json.loads(config.PERSONS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return empty_store()


def save_persons(store: dict) -> None:
    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    config.PERSONS_PATH.write_text(json.dumps(store, indent=2), encoding="utf-8")


def upsert_person(
    store: dict,
    *,
    person_id: str,
    name: str,
    email: str,
    phone: str,
    role_folder: str,
    filename: str,
    source_path: str,
    tags: list[str],
    snippet: str,
    suppressed: bool = False,
    suppress_reasons: str = "",
    features: dict | None = None,
) -> None:
    persons: dict = store.setdefault("persons", {})
    rec = persons.get(person_id) or {
        "person_id": person_id,
        "name": name or "Unknown",
        "emails": [],
        "phones": [],
        "roles": [],
        "files": [],
        "source_paths": [],
        "tags": [],
        "snippets": [],
        "has_email": False,
        "suppressed": False,
        "suppress_reasons": "",
        "contact_score": 0,
        "features": {},
    }
    if name and name != "Unknown":
        # prefer longer / non-unknown names
        if rec["name"] in ("", "Unknown") or (len(name) > len(rec["name"]) and not name.isdigit()):
            rec["name"] = name
    if email and email not in rec["emails"]:
        rec["emails"].append(email)
    if phone and phone not in rec["phones"]:
        rec["phones"].append(phone)
    if role_folder and role_folder not in rec["roles"]:
        rec["roles"].append(role_folder)
    if filename and filename not in rec["files"]:
        rec["files"].append(filename)
    if source_path and source_path not in rec["source_paths"]:
        rec["source_paths"].append(source_path)
    for t in tags:
        if t not in rec["tags"]:
            rec["tags"].append(t)
    snip = (snippet or "").strip().replace("\n", " ")
    if snip and snip not in rec["snippets"]:
        rec["snippets"] = ([snip[:400]] + rec["snippets"])[:3]
    rec["has_email"] = bool(rec["emails"])
    if suppressed:
        rec["suppressed"] = True
        rec["suppress_reasons"] = suppress_reasons or rec.get("suppress_reasons") or ""
    if features:
        from .features import merge as merge_features

        rec["features"] = merge_features(rec.get("features"), features)
    rec["contact_score"] = (2 if rec["emails"] else 0) + (1 if rec["phones"] else 0)
    persons[person_id] = rec


def recompute_stats(store: dict) -> dict:
    persons = store.get("persons") or {}
    n = len(persons)
    with_email = sum(1 for p in persons.values() if p.get("has_email"))
    suppressed = sum(1 for p in persons.values() if p.get("suppressed"))
    multi_role = sum(1 for p in persons.values() if len(p.get("roles") or []) > 1)
    tag_counts: dict[str, int] = {}
    for p in persons.values():
        for t in p.get("tags") or []:
            tag_counts[t] = tag_counts.get(t, 0) + 1
    stats = {
        "people": n,
        "with_email": with_email,
        "without_email": n - with_email,
        "suppressed": suppressed,
        "multi_role": multi_role,
        "tag_counts": dict(sorted(tag_counts.items(), key=lambda x: -x[1])),
    }
    store["stats"] = stats
    return stats


def search_persons(
    store: dict,
    query: str,
    *,
    role_filter: str | None = None,
    require_email: bool = False,
    exclude_suppressed: bool = False,
    limit: int = 20,
) -> list[dict]:
    q = (query or "").lower().strip()
    hits: list[tuple[int, dict]] = []
    for p in (store.get("persons") or {}).values():
        if role_filter and role_filter not in (p.get("roles") or []):
            # partial match folder name
            if not any(role_filter.lower() in r.lower() for r in (p.get("roles") or [])):
                continue
        if require_email and not p.get("has_email"):
            continue
        if exclude_suppressed and p.get("suppressed"):
            continue
        blob = " ".join(
            [
                p.get("name") or "",
                " ".join(p.get("emails") or []),
                " ".join(p.get("phones") or []),
                " ".join(p.get("roles") or []),
                " ".join(p.get("tags") or []),
                " ".join(p.get("files") or []),
                " ".join(p.get("snippets") or []),
            ]
        ).lower()
        score = 0
        if not q:
            score = p.get("contact_score") or 0
        else:
            for token in q.split():
                if token in blob:
                    score += 2
            if q in blob:
                score += 5
            if (p.get("name") or "").lower() in q or q in (p.get("name") or "").lower():
                score += 8
            for e in p.get("emails") or []:
                if q in e.lower():
                    score += 10
        if score > 0 or not q:
            hits.append((score, p))
    hits.sort(key=lambda x: (-x[0], -(x[1].get("contact_score") or 0), x[1].get("name") or ""))
    return [p for _, p in hits[:limit]]


def format_person_card(p: dict) -> str:
    f = p.get("features") or {}
    feat_bits = []
    if f.get("years_experience") is not None:
        feat_bits.append(f"{f['years_experience']}y")
    if f.get("seniority"):
        feat_bits.append(str(f["seniority"]))
    if f.get("last_title"):
        feat_bits.append(str(f["last_title"]))
    if f.get("location"):
        feat_bits.append(str(f["location"]))
    feats = f" | {' · '.join(feat_bits)}" if feat_bits else ""
    return (
        f"- {p.get('name') or 'Unknown'} | "
        f"{(p.get('emails') or ['no email'])[0]} | "
        f"{(p.get('phones') or ['no phone'])[0]} | "
        f"roles={','.join(p.get('roles') or [])} | "
        f"tags={','.join((p.get('tags') or [])[:6])} | "
        f"files={len(p.get('files') or [])}"
        + feats
        + (f" | SUPPRESSED({p.get('suppress_reasons')})" if p.get("suppressed") else "")
    )


def coverage_report(store: dict, role_filter: str | None = None) -> str:
    persons = list((store.get("persons") or {}).values())
    if role_filter:
        persons = [
            p
            for p in persons
            if any(role_filter.lower() in r.lower() for r in (p.get("roles") or []))
        ]
    n = len(persons)
    if n == 0:
        return "No people in store for this filter."
    with_email = sum(1 for p in persons if p.get("has_email"))
    military = sum(1 for p in persons if "military" in (p.get("tags") or []))
    embedded = sum(1 for p in persons if "embedded_iot" in (p.get("tags") or []))
    uav_p = sum(1 for p in persons if "uav_pilot" in (p.get("tags") or []))
    uav_t = sum(1 for p in persons if "uav_tech" in (p.get("tags") or []))
    suppressed = sum(1 for p in persons if p.get("suppressed"))
    multi = sum(1 for p in persons if len(p.get("roles") or []) > 1)
    scope = role_filter or "ALL"
    return (
        f"Coverage ({scope}):\n"
        f"  people: {n}\n"
        f"  with_email: {with_email} ({100*with_email/n:.0f}%)\n"
        f"  without_email: {n-with_email}\n"
        f"  military-tagged: {military}\n"
        f"  embedded/iot-tagged: {embedded}\n"
        f"  uav_pilot-tagged: {uav_p}\n"
        f"  uav_tech-tagged: {uav_t}\n"
        f"  multi-role people: {multi}\n"
        f"  suppressed (sent/blocklist): {suppressed}\n"
    )
