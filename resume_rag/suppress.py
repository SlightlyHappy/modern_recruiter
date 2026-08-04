"""Load email suppress list from local blocklist."""

from __future__ import annotations

import json
import re

from . import config


def _norm_email(e: str) -> str:
    return (e or "").strip().lower().rstrip(".,;")


def load_suppress() -> dict:
    """
    Returns:
      {
        "emails": {email: {"reasons": [...], "sources": [...]}},
        "updated_from": [...]
      }
    """
    emails: dict[str, dict] = {}
    sources: list[str] = []

    def add(email: str, reason: str, source: str) -> None:
        email = _norm_email(email)
        if not email or "@" not in email:
            return
        rec = emails.setdefault(email, {"reasons": [], "sources": []})
        if reason not in rec["reasons"]:
            rec["reasons"].append(reason)
        if source not in rec["sources"]:
            rec["sources"].append(source)

    bl = config.LOCAL_BLOCKLIST_PATH
    if bl is not None and bl.is_file():
        sources.append(str(bl))
        for line in bl.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.search(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", line, re.I)
            if m:
                add(m.group(0), "local_blocklist", bl.name)

    data = {"emails": emails, "sources": sources, "count": len(emails)}
    try:
        if config.RAG_HOME is not None and config.SUPPRESS_PATH is not None:
            config.RAG_HOME.mkdir(parents=True, exist_ok=True)
            config.SUPPRESS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass
    return data


def is_suppressed(email: str, suppress: dict | None) -> bool:
    if not suppress or not email:
        return False
    return _norm_email(email) in (suppress.get("emails") or {})


def suppress_reason(email: str, suppress: dict | None) -> str:
    if not suppress:
        return ""
    rec = (suppress.get("emails") or {}).get(_norm_email(email))
    if not rec:
        return ""
    return ",".join(rec.get("reasons") or [])
