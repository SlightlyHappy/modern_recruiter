"""Role/skill taxonomy for free tagging + query boosts.

Backed by the active domain pack (see resume_rag.domain_pack) — generic by
default, swappable for any domain via RESUME_TAXONOMY_PATH.
"""

from __future__ import annotations

import re
from typing import Iterable

from . import domain_pack

ROLE_ALIASES: dict[str, list[str]] = domain_pack.role_aliases()
SKILL_PATTERNS: dict[str, list[str]] = domain_pack.skill_patterns()
QUERY_SYNONYMS: dict[str, list[str]] = domain_pack.query_synonyms()


def tag_text(text: str) -> list[str]:
    low = text.lower()
    tags: list[str] = []
    for tag, patterns in SKILL_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, low, re.I):
                tags.append(tag)
                break
    return tags


def expand_query(query: str) -> str:
    words = re.findall(r"[a-z0-9+#.]+", query.lower())
    extra: list[str] = []
    for w in words:
        for syn in QUERY_SYNONYMS.get(w, []):
            if syn not in query.lower():
                extra.append(syn)
    if not extra:
        return query
    return query + " " + " ".join(extra)


def role_boost_tags(role_folder: str | None) -> list[str]:
    if not role_folder:
        return []
    key2 = role_folder.lower().replace("_", " ")
    for canon, aliases in ROLE_ALIASES.items():
        if canon in key2 or key2 in canon:
            return [canon] + aliases
    return [key2]


def score_taxonomy_overlap(query: str, tags: Iterable[str]) -> float:
    qtags = set(tag_text(query))
    ptags = set(tags or [])
    if not qtags or not ptags:
        return 0.0
    inter = len(qtags & ptags)
    return inter / max(len(qtags), 1)
