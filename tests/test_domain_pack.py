import json

import pytest


@pytest.fixture(autouse=True)
def isolate_home(monkeypatch, tmp_path):
    monkeypatch.delenv("RESUME_TAXONOMY_PATH", raising=False)
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    yield


def test_load_pack_defaults_to_bundled_generic_pack():
    from resume_rag import domain_pack

    pack = domain_pack.load_pack()
    assert "operations" in pack["role_aliases"]
    assert "uav_pilot" not in pack["skill_patterns"]


def test_env_var_overrides_default_pack(monkeypatch, tmp_path):
    custom = tmp_path / "custom_pack.json"
    custom.write_text(
        json.dumps({"role_aliases": {"custom role": ["custom alias"]}, "skill_patterns": {}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("RESUME_TAXONOMY_PATH", str(custom))

    from resume_rag import domain_pack

    pack = domain_pack.load_pack()
    assert pack["role_aliases"] == {"custom role": ["custom alias"]}


def test_saved_config_path_used_when_no_env_var(tmp_path):
    from resume_rag import domain_pack, user_config

    custom = tmp_path / "saved_pack.json"
    custom.write_text(json.dumps({"role_aliases": {"x": ["y"]}}), encoding="utf-8")
    user_config.save({"taxonomy_path": str(custom)})

    pack = domain_pack.load_pack()
    assert pack["role_aliases"] == {"x": ["y"]}


def test_missing_or_corrupt_pack_falls_back_to_default(monkeypatch, tmp_path):
    monkeypatch.setenv("RESUME_TAXONOMY_PATH", str(tmp_path / "does_not_exist.json"))

    from resume_rag import domain_pack

    pack = domain_pack.load_pack()
    assert "operations" in pack["role_aliases"]


def test_aerospace_defence_example_pack_is_valid_json_with_expected_shape():
    from resume_rag import domain_pack

    pack_path = domain_pack.PACKAGE_DIR.parent / "examples" / "domain_packs" / "aerospace_defence.json"
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert "uav_pilot" in pack["skill_patterns"]
    assert any(c["id"] == "uav_pilot" for c in pack["scorecards"])
