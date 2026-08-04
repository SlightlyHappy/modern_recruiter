"""Global user config: ~/.modern-recruiter/config.json — provider keys, corpus path.

Never contains candidate data. Distinct from the per-corpus `.modern-recruiter/`
folder that `resume_rag.config` creates inside the resume corpus itself, which
holds the index and never holds API keys.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path


def global_config_dir() -> Path:
    override = os.environ.get("MODERN_RECRUITER_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".modern-recruiter"


def global_config_path() -> Path:
    return global_config_dir() / "config.json"


def load() -> dict:
    path = global_config_path()
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save(data: dict) -> None:
    path = global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        pass  # Windows ACLs work differently; best-effort only
