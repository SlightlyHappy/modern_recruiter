import json
import os

import pytest


@pytest.fixture(autouse=True)
def isolate_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / ".modern-recruiter"))
    yield


def test_load_returns_empty_dict_when_no_file():
    from resume_rag import user_config

    assert user_config.load() == {}


def test_save_then_load_round_trips():
    from resume_rag import user_config

    user_config.save({"corpus_path": "/some/path", "provider_order": ["openrouter"]})
    result = user_config.load()
    assert result["corpus_path"] == "/some/path"
    assert result["provider_order"] == ["openrouter"]


def test_save_creates_parent_dir(tmp_path):
    from resume_rag import user_config

    target = user_config.global_config_path()
    assert not target.parent.exists()
    user_config.save({"corpus_path": "/x"})
    assert target.is_file()


def test_save_sets_restrictive_permissions(tmp_path):
    from resume_rag import user_config

    user_config.save({"corpus_path": "/x"})
    path = user_config.global_config_path()
    if os.name != "nt":
        mode = path.stat().st_mode & 0o777
        assert mode == 0o600


def test_load_returns_empty_dict_on_corrupt_json():
    from resume_rag import user_config

    path = user_config.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")
    assert user_config.load() == {}
