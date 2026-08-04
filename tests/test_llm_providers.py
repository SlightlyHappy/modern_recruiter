from unittest.mock import MagicMock, patch

import pytest

from resume_rag import config, llm, user_config


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    for name in (
        "OPENROUTER_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.setattr(config, name, "")
    yield


def test_chat_openai_parses_response(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"choices": [{"message": {"content": "hello from openai"}}]}
    with patch("resume_rag.llm.requests.post", return_value=fake_resp):
        result = llm.chat_openai("gpt-4o-mini", "sys", "user")
    assert result == "hello from openai"


def test_chat_openai_raises_without_key():
    with pytest.raises(RuntimeError, match="openai_no_key"):
        llm.chat_openai("gpt-4o-mini", "sys", "user")


def test_chat_anthropic_parses_response(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test-key")
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"content": [{"type": "text", "text": "hello from claude"}]}
    with patch("resume_rag.llm.requests.post", return_value=fake_resp):
        result = llm.chat_anthropic("claude-haiku-4-5", "sys", "user")
    assert result == "hello from claude"


def test_chat_anthropic_raises_without_key():
    with pytest.raises(RuntimeError, match="anthropic_no_key"):
        llm.chat_anthropic("claude-haiku-4-5", "sys", "user")


def test_chat_ollama_local_parses_response_no_key_needed():
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"message": {"content": "hello from local ollama"}}
    with patch("resume_rag.llm.requests.post", return_value=fake_resp):
        result = llm.chat_ollama_local("llama3.1", "sys", "user")
    assert result == "hello from local ollama"


def test_candidate_chain_respects_saved_provider_order(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k1")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "k2")
    user_config.save({"provider_order": ["anthropic", "openai"]})
    chain = llm._candidate_chain()
    seen = []
    for provider, _model in chain:
        if provider not in seen:
            seen.append(provider)
    assert seen[0] == "anthropic"
    assert seen[1] == "openai"


def test_candidate_chain_skips_unconfigured_providers():
    assert llm._candidate_chain() == []


def test_candidate_chain_includes_ollama_local_when_selected():
    user_config.save({"provider_order": ["ollama_local"]})
    chain = llm._candidate_chain()
    providers = {p for p, _m in chain}
    assert "ollama_local" in providers
