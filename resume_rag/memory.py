"""Writable brain memory: hiring decisions, notes, and local suppressions.

Retrieval alone is amnesiac — every session re-derives verdicts that were
already made. This module is the other half: an append-only record of what was
decided about whom, so agents and the CLI can both read history back into
context and stop relitigating settled candidates.

Storage is JSONL (append-only, human-greppable, crash-safe). Nothing is ever
mutated in place; a changed verdict is a new row and the latest row wins.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config

_lock = threading.Lock()

VERDICTS = {"ADVANCE", "HOLD", "PASS", "YES", "NO", "MAYBE", "HIRED", "REJECTED", "CONTACTED"}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _append(path: Path, row: dict) -> dict:
    with _lock:
        config.RAG_HOME.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return row


def _read_all(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


def record_decision(
    *,
    person_id: str,
    verdict: str,
    reason: str = "",
    mandate_id: str = "",
    mandate_text: str = "",
    person_name: str = "",
    actor: str = "agent",
    evidence: list[str] | None = None,
) -> dict:
    """Append one decision. Later rows supersede earlier ones for the same pair."""
    v = (verdict or "").strip().upper()
    if not person_id:
        raise ValueError("person_id required")
    if v not in VERDICTS:
        raise ValueError(f"verdict must be one of {sorted(VERDICTS)}; got {verdict!r}")
    row = {
        "ts": _now(),
        "person_id": person_id,
        "person_name": person_name,
        "verdict": v,
        "reason": (reason or "").strip(),
        "mandate_id": mandate_id or "",
        "mandate_text": mandate_text or "",
        "actor": actor or "agent",
        "evidence": evidence or [],
    }
    return _append(config.DECISIONS_PATH, row)


def all_decisions() -> list[dict]:
    return _read_all(config.DECISIONS_PATH)


def decisions_for(person_id: str, mandate_id: str | None = None) -> list[dict]:
    rows = [d for d in all_decisions() if d.get("person_id") == person_id]
    if mandate_id:
        rows = [d for d in rows if (d.get("mandate_id") or "") == mandate_id]
    return rows


def latest_decision(person_id: str, mandate_id: str | None = None) -> dict | None:
    rows = decisions_for(person_id, mandate_id)
    return rows[-1] if rows else None


def latest_decision_map(mandate_id: str | None = None) -> dict[str, dict]:
    """person_id → most recent decision. One pass, so callers can annotate results cheaply."""
    out: dict[str, dict] = {}
    for d in all_decisions():
        if mandate_id and (d.get("mandate_id") or "") != mandate_id:
            continue
        pid = d.get("person_id")
        if pid:
            out[pid] = d
    return out


def decided_person_ids(verdicts: Iterable[str] | None = None, mandate_id: str | None = None) -> set[str]:
    want = {v.upper() for v in verdicts} if verdicts else None
    out: set[str] = set()
    for pid, d in latest_decision_map(mandate_id).items():
        if want is None or (d.get("verdict") or "").upper() in want:
            out.add(pid)
    return out


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------


def record_note(
    *,
    person_id: str,
    text: str,
    person_name: str = "",
    actor: str = "agent",
    tags: list[str] | None = None,
) -> dict:
    if not person_id:
        raise ValueError("person_id required")
    if not (text or "").strip():
        raise ValueError("note text required")
    row = {
        "ts": _now(),
        "person_id": person_id,
        "person_name": person_name,
        "text": text.strip(),
        "tags": tags or [],
        "actor": actor or "agent",
    }
    return _append(config.NOTES_PATH, row)


def notes_for(person_id: str) -> list[dict]:
    return [n for n in _read_all(config.NOTES_PATH) if n.get("person_id") == person_id]


def all_notes() -> list[dict]:
    return _read_all(config.NOTES_PATH)


# ---------------------------------------------------------------------------
# History bundle (what agents inject back into context)
# ---------------------------------------------------------------------------


def history_for(person_id: str, mandate_id: str | None = None) -> dict[str, Any]:
    decs = decisions_for(person_id, mandate_id)
    notes = notes_for(person_id)
    latest = decs[-1] if decs else None
    return {
        "person_id": person_id,
        "latest_verdict": (latest or {}).get("verdict"),
        "latest_reason": (latest or {}).get("reason"),
        "latest_ts": (latest or {}).get("ts"),
        "decision_count": len(decs),
        "decisions": decs,
        "notes": notes,
    }


def summarize_history(person_id: str, mandate_id: str | None = None) -> str:
    """One-line prior-decision summary for prompt injection."""
    h = history_for(person_id, mandate_id)
    if not h["decision_count"] and not h["notes"]:
        return ""
    bits = []
    if h["latest_verdict"]:
        bits.append(f"prior verdict {h['latest_verdict']} ({h['latest_ts']})")
        if h["latest_reason"]:
            bits.append(f"reason: {h['latest_reason']}")
    if h["notes"]:
        bits.append(f"{len(h['notes'])} note(s); latest: {h['notes'][-1]['text'][:160]}")
    return " | ".join(bits)


# ---------------------------------------------------------------------------
# Local blocklist (agent-writable suppression)
# ---------------------------------------------------------------------------


def add_local_block(email: str, reason: str = "manual") -> dict:
    """Add an email to the locally-managed blocklist read by suppress.load_suppress()."""
    e = (email or "").strip().lower()
    if not e or "@" not in e:
        raise ValueError("valid email required")
    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    existing = set()
    if config.LOCAL_BLOCKLIST_PATH.is_file():
        for line in config.LOCAL_BLOCKLIST_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                existing.add(line.split("#")[0].strip().lower())
    already = e in existing
    if not already:
        with config.LOCAL_BLOCKLIST_PATH.open("a", encoding="utf-8") as f:
            f.write(f"{e}  # {reason} @ {_now()}\n")
    return {"email": e, "added": not already, "already_present": already, "reason": reason}


def local_block_count() -> int:
    if not config.LOCAL_BLOCKLIST_PATH.is_file():
        return 0
    n = 0
    for line in config.LOCAL_BLOCKLIST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            n += 1
    return n


def stats() -> dict[str, Any]:
    decs = all_decisions()
    by_verdict: dict[str, int] = {}
    for d in decs:
        v = (d.get("verdict") or "?").upper()
        by_verdict[v] = by_verdict.get(v, 0) + 1
    return {
        "decisions": len(decs),
        "people_decided": len({d.get("person_id") for d in decs if d.get("person_id")}),
        "by_verdict": dict(sorted(by_verdict.items(), key=lambda x: -x[1])),
        "notes": len(all_notes()),
        "local_blocklist": local_block_count(),
    }
