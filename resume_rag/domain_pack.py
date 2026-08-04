"""Loads the active domain pack: role aliases, skill patterns, query synonyms,
and scorecards. Ships with a generic default. Point RESUME_TAXONOMY_PATH (env
var) or "taxonomy_path" in ~/.modern-recruiter/config.json at any other
domain-pack JSON — see examples/domain_packs/ for a worked example built from
a real UAV/aerospace/defence recruiting taxonomy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import user_config

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_PACK_PATH = PACKAGE_DIR / "domain_packs" / "default.json"


def active_pack_path() -> Path:
    env = os.environ.get("RESUME_TAXONOMY_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    saved = (user_config.load().get("taxonomy_path") or "").strip()
    if saved:
        return Path(saved).expanduser()
    return DEFAULT_PACK_PATH


def load_pack() -> dict[str, Any]:
    path = active_pack_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("role_aliases", {})
        data.setdefault("skill_patterns", {})
        data.setdefault("query_synonyms", {})
        data.setdefault("scorecards", [])
        return data
    except Exception:
        return json.loads(DEFAULT_PACK_PATH.read_text(encoding="utf-8"))


def role_aliases() -> dict[str, list[str]]:
    return load_pack()["role_aliases"]


def skill_patterns() -> dict[str, list[str]]:
    return load_pack()["skill_patterns"]


def query_synonyms() -> dict[str, list[str]]:
    return load_pack()["query_synonyms"]


def scorecards() -> list[dict[str, Any]]:
    return load_pack()["scorecards"]
