"""Shared fixtures: every test gets an isolated ~/.modern-recruiter and a
guarantee that resume_rag.config's module-global corpus state doesn't leak
between tests that don't explicitly ask for it.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_global_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RESUME_CORPUS", raising=False)
    monkeypatch.delenv("RESUME_TAXONOMY_PATH", raising=False)
    yield
