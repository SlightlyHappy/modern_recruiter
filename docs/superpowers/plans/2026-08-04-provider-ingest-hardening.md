# Provider Expansion & Ingest Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add OpenAI, Anthropic, and fully-local Ollama as chat providers (on top of the existing OpenRouter/Gemini/Ollama Cloud), and make ingest survive real-world messy resume corpora: DOCX, mislabeled files, flat folders, and silent failures on scanned images.

**Architecture:** `llm.py`'s three hardcoded provider functions become six, dispatched through a small provider-id table so `_candidate_chain()` can be driven by a user-configured `provider_order` instead of a hardcoded sequence. `extract.py` gains a magic-byte sniffer that `ingest.py`'s `collect_docs()` routes through instead of trusting file extensions, plus a recursive glob and a flat-folder fallback in `discover_role_folders()`.

**Tech Stack:** Python 3.10+, `requests` (existing dependency), `python-docx` (new dependency), pytest, `unittest.mock`.

## Global Constraints

- **No git operations of any kind during this plan** — same as Plan 1: no `.git` yet, deliberately. No `git init`/`add`/`commit`. Final commit happens once, in Plan 4.
- **No candidate data, ever.** All test fixtures are synthetic, created fresh in this plan or previous ones.
- **No secrets in the repo.** Provider keys stay in `~/.modern-recruiter/config.json` only.
- Requires Plan 1 complete: `resume_rag/config.py`'s `configure()`/`resolve_corpus_root()`, `resume_rag/user_config.py`, and `agent_resume/wizard.py`'s `PROVIDERS` list / `run_interactive()` all exist as written there.
- Do not touch the `"Bear Systems"` / `bearsystems.in` strings in `llm.py` (`chat_openrouter`/`_stream_openrouter`'s `X-Title`/`HTTP-Referer` headers) — that's Plan 3's job (de-branding). This plan only adds new functions around them.
- Python >=3.10.

---

### Task 1: Provider registry — OpenAI, Anthropic, local Ollama

**Files:**
- Modify: `resume_rag/config.py` (insert new constants)
- Modify: `resume_rag/llm.py` (new chat/stream functions, generalized `_candidate_chain`/`_call`/`_STREAMERS`)
- Test: `tests/test_llm_providers.py`

**Interfaces:**
- Consumes: `config.configure()` (Plan 1 Task 1), `user_config.load()/save()` (Plan 1 Task 1)
- Produces: `llm.chat_openai(model, system, user, timeout=120) -> str`, `llm.chat_anthropic(...) -> str`, `llm.chat_ollama_local(...) -> str`, `llm._candidate_chain() -> list[tuple[str, str]]` now provider-order-aware, `llm.DEFAULT_PROVIDER_ORDER: list[str]` (used by Task 2's wizard).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_llm_providers.py`:

```python
from unittest.mock import MagicMock, patch

import pytest

from resume_rag import config, llm, user_config


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    for name in ("OPENROUTER_API_KEY", "GOOGLE_API_KEY", "OLLAMA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llm_providers.py -v`
Expected: `AttributeError: module 'resume_rag.llm' has no attribute 'chat_openai'` (and similar for the others).

- [ ] **Step 3: Insert new config constants**

In `resume_rag/config.py`, immediately after the `OLLAMA_CLOUD_CHAT = [...]` list (added in Plan 1 Task 1, Step 4) and before `GEMINI_EMBED_MODEL = ...`, insert:

```python
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or ""
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
OPENAI_CHAT_MODEL = os.environ.get("RESUME_OPENAI_MODEL", "gpt-4o-mini")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY") or ""
ANTHROPIC_API_BASE = os.environ.get("ANTHROPIC_API_BASE", "https://api.anthropic.com").rstrip("/")
ANTHROPIC_CHAT_MODEL = os.environ.get("RESUME_ANTHROPIC_MODEL", "claude-haiku-4-5")

OLLAMA_LOCAL_BASE = os.environ.get("RESUME_OLLAMA_LOCAL_BASE", "http://localhost:11434").rstrip("/")
OLLAMA_LOCAL_CHAT_MODEL = os.environ.get("RESUME_OLLAMA_LOCAL_MODEL", "llama3.1")
```

- [ ] **Step 4: Add the new chat functions to `resume_rag/llm.py`**

Immediately after `chat_ollama_cloud(...)` (before `def _candidate_chain()`), insert:

```python
def chat_openai(model: str, system: str, user: str, timeout: int = 120) -> str:
    if not config.OPENAI_API_KEY:
        raise RuntimeError("openai_no_key")
    headers = {
        "Authorization": f"Bearer {config.OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.15,
    }
    r = requests.post(
        f"{config.OPENAI_API_BASE}/chat/completions", headers=headers, json=payload, timeout=timeout
    )
    if r.status_code == 429:
        raise RuntimeError(f"rate_limited:{model}")
    if r.status_code >= 400:
        raise RuntimeError(f"http_{r.status_code}:{model}:{r.text[:220]}")
    data = r.json()
    if data.get("error"):
        raise RuntimeError(f"api_error:{model}:{data['error']}")
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"no_choices:{model}")
    content = (choices[0].get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError(f"empty:{model}")
    return content.strip()


def chat_anthropic(model: str, system: str, user: str, timeout: int = 120) -> str:
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError("anthropic_no_key")
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": 4096,
        "temperature": 0.15,
    }
    r = requests.post(
        f"{config.ANTHROPIC_API_BASE}/v1/messages", headers=headers, json=payload, timeout=timeout
    )
    if r.status_code == 429:
        raise RuntimeError(f"rate_limited:{model}")
    if r.status_code >= 400:
        raise RuntimeError(f"http_{r.status_code}:{model}:{r.text[:220]}")
    data = r.json()
    blocks = data.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    if not text:
        raise RuntimeError(f"empty:{model}")
    return text


def chat_ollama_local(model: str, system: str, user: str, timeout: int = 180) -> str:
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0.15},
    }
    r = requests.post(f"{config.OLLAMA_LOCAL_BASE}/api/chat", json=payload, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"http_{r.status_code}:ollama_local:{model}:{r.text[:220]}")
    data = r.json()
    content = (data.get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError(f"empty_ollama_local:{model}")
    return content.strip()
```

- [ ] **Step 5: Replace `_candidate_chain()` and `_call()`**

Replace:

```python
def _candidate_chain() -> list[tuple[str, str]]:
    """Ordered (provider, model) attempts, last-known-good hoisted to the front."""
    chain: list[tuple[str, str]] = []
    if config.OPENROUTER_API_KEY:
        chain += [("openrouter", m) for m in list_openrouter_free_chat()]
    if config.GOOGLE_API_KEY:
        chain += [("gemini", m) for m in config.GEMINI_CHAT]
    if config.OLLAMA_API_KEY:
        chain += [("ollama_cloud", m) for m in config.OLLAMA_CLOUD_CHAT]

    last = get_last_good_model()
    if last and last in chain:
        chain.remove(last)
        chain.insert(0, last)
    return chain


def _call(provider: str, model: str, system: str, user: str) -> str:
    if provider == "openrouter":
        return chat_openrouter(model, system, user)
    if provider == "gemini":
        return chat_gemini(model, system, user)
    if provider == "ollama_cloud":
        return chat_ollama_cloud(model, system, user)
    raise RuntimeError(f"unknown_provider:{provider}")
```

with:

```python
DEFAULT_PROVIDER_ORDER = ["openrouter", "gemini", "ollama_cloud", "openai", "anthropic", "ollama_local"]

_PROVIDER_KEY_CHECK = {
    "openrouter": lambda: bool(config.OPENROUTER_API_KEY),
    "gemini": lambda: bool(config.GOOGLE_API_KEY),
    "ollama_cloud": lambda: bool(config.OLLAMA_API_KEY),
    "openai": lambda: bool(config.OPENAI_API_KEY),
    "anthropic": lambda: bool(config.ANTHROPIC_API_KEY),
    "ollama_local": lambda: True,  # no key required; a dead local server just fails per-call
}

_PROVIDER_MODELS = {
    "openrouter": lambda: list_openrouter_free_chat(),
    "gemini": lambda: list(config.GEMINI_CHAT),
    "ollama_cloud": lambda: list(config.OLLAMA_CLOUD_CHAT),
    "openai": lambda: [config.OPENAI_CHAT_MODEL],
    "anthropic": lambda: [config.ANTHROPIC_CHAT_MODEL],
    "ollama_local": lambda: [config.OLLAMA_LOCAL_CHAT_MODEL],
}


def _configured_provider_order() -> list[str]:
    from . import user_config

    saved = user_config.load().get("provider_order") or []
    ordered = [p for p in saved if p in _PROVIDER_KEY_CHECK]
    for p in DEFAULT_PROVIDER_ORDER:
        if p not in ordered:
            ordered.append(p)
    return ordered


def _candidate_chain() -> list[tuple[str, str]]:
    """Ordered (provider, model) attempts, last-known-good hoisted to the front.

    ollama_local has no API key to gate it, so it is only eligible when the
    user explicitly opted in via `provider_order` (set by `modern-recruiter
    init`) — otherwise every machine with a stray local Ollama daemon running
    would silently become a candidate.
    """
    from . import user_config

    chain: list[tuple[str, str]] = []
    saved_order = _configured_provider_order()
    opted_in = set(user_config.load().get("provider_order") or [])
    for provider in saved_order:
        if provider == "ollama_local" and "ollama_local" not in opted_in:
            continue
        if not _PROVIDER_KEY_CHECK[provider]():
            continue
        chain += [(provider, m) for m in _PROVIDER_MODELS[provider]()]

    last = get_last_good_model()
    if last and last in chain:
        chain.remove(last)
        chain.insert(0, last)
    return chain


def _call(provider: str, model: str, system: str, user: str) -> str:
    if provider == "openrouter":
        return chat_openrouter(model, system, user)
    if provider == "gemini":
        return chat_gemini(model, system, user)
    if provider == "ollama_cloud":
        return chat_ollama_cloud(model, system, user)
    if provider == "openai":
        return chat_openai(model, system, user)
    if provider == "anthropic":
        return chat_anthropic(model, system, user)
    if provider == "ollama_local":
        return chat_ollama_local(model, system, user)
    raise RuntimeError(f"unknown_provider:{provider}")
```

- [ ] **Step 6: Add streaming variants and register them**

Immediately after `_stream_ollama(...)` (before `_STREAMERS = {...}`), insert:

```python
def _stream_openai(model: str, system: str, user: str, timeout: int = 180):
    headers = {
        "Authorization": f"Bearer {config.OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.15,
        "stream": True,
    }
    with requests.post(
        f"{config.OPENAI_API_BASE}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
        stream=True,
    ) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"http_{r.status_code}:{model}:{r.text[:200]}")
        got = False
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            for ch in obj.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    got = True
                    yield piece
        if not got:
            raise RuntimeError(f"empty_stream:{model}")


def _stream_anthropic(model: str, system: str, user: str, timeout: int = 180):
    headers = {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": 4096,
        "temperature": 0.15,
        "stream": True,
    }
    with requests.post(
        f"{config.ANTHROPIC_API_BASE}/v1/messages",
        headers=headers,
        json=payload,
        timeout=timeout,
        stream=True,
    ) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"http_{r.status_code}:{model}:{r.text[:200]}")
        got = False
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            try:
                obj = json.loads(raw[5:].strip())
            except Exception:
                continue
            if obj.get("type") == "content_block_delta":
                piece = (obj.get("delta") or {}).get("text") or ""
                if piece:
                    got = True
                    yield piece
        if not got:
            raise RuntimeError(f"empty_stream:{model}")


def _stream_ollama_local(model: str, system: str, user: str, timeout: int = 180):
    payload = {
        "model": model,
        "stream": True,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0.15},
    }
    with requests.post(
        f"{config.OLLAMA_LOCAL_BASE}/api/chat", json=payload, timeout=timeout, stream=True
    ) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"http_{r.status_code}:ollama_local:{model}:{r.text[:200]}")
        got = False
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            piece = (obj.get("message") or {}).get("content") or ""
            if piece:
                got = True
                yield piece
            if obj.get("done"):
                break
        if not got:
            raise RuntimeError(f"empty_ollama_local_stream:{model}")
```

Replace:

```python
_STREAMERS = {
    "openrouter": _stream_openrouter,
    "gemini": _stream_gemini,
    "ollama_cloud": _stream_ollama,
}
```

with:

```python
_STREAMERS = {
    "openrouter": _stream_openrouter,
    "gemini": _stream_gemini,
    "ollama_cloud": _stream_ollama,
    "openai": _stream_openai,
    "anthropic": _stream_anthropic,
    "ollama_local": _stream_ollama_local,
}
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `pytest tests/test_llm_providers.py -v`
Expected: all tests PASS. Also re-run `pytest tests/ -v` in full to confirm nothing from Plan 1 regressed.

---

### Task 2: Wizard — add the new providers to the setup flow

**Files:**
- Modify: `agent_resume/wizard.py`
- Modify: `tests/test_wizard.py`

**Interfaces:**
- Consumes: `llm.DEFAULT_PROVIDER_ORDER` (Task 1)
- Produces: `wizard.run_interactive()` now prompts for 5 keyed providers + 1 local-Ollama yes/no, in that order, and saves `"provider_order"` reflecting exactly what the user opted into, in the order they opted in.

- [ ] **Step 1: Update `tests/test_wizard.py`'s existing test and add a new one**

Replace the existing `test_run_interactive_writes_global_config` function body's `answers` line:

```python
    answers = ["", "", "", str(corpus), "n"]
```

with:

```python
    # 5 provider-key prompts (all skipped) + local-Ollama y/n (skipped) + corpus path + ingest-now n
    answers = ["", "", "", "", "", "n", str(corpus), "n"]
```

Then append this new test to the end of the file:

```python
def test_run_interactive_records_provider_order_in_opt_in_order(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    corpus = tmp_path / "resumes"
    corpus.mkdir()

    from agent_resume import wizard

    # openrouter blank(skip), gemini="k1"(opt in), ollama_cloud blank(skip),
    # openai="k2"(opt in), anthropic blank(skip), local-ollama="y"(opt in),
    # corpus path, decline ingest.
    answers = ["", "k1", "", "k2", "", "y", str(corpus), "n"]
    result = wizard.run_interactive(stdin_lines=answers)

    assert result["provider_order"] == ["gemini", "openai", "ollama_local"]
    assert result["GOOGLE_API_KEY"] == "k1"
    assert result["OPENAI_API_KEY"] == "k2"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_wizard.py -v`
Expected: `test_run_interactive_writes_global_config` FAILs with an `IndexError` or wrong-prompt-answer mismatch (old 5-item `answers` list is now too short for the updated `PROVIDERS`/local-Ollama flow this task is about to add); `test_run_interactive_records_provider_order_in_opt_in_order` FAILs with `KeyError: 'provider_order'`.

- [ ] **Step 3: Update `agent_resume/wizard.py`**

Replace the `PROVIDERS` list:

```python
PROVIDERS: list[tuple[str, str, str]] = [
    ("openrouter", "OPENROUTER_API_KEY", "OpenRouter (many models, free tier available)"),
    ("gemini", "GOOGLE_API_KEY", "Google Gemini"),
    ("ollama_cloud", "OLLAMA_API_KEY", "Ollama Cloud"),
]
```

with:

```python
PROVIDERS: list[tuple[str, str, str]] = [
    ("openrouter", "OPENROUTER_API_KEY", "OpenRouter (many models, free tier available)"),
    ("gemini", "GOOGLE_API_KEY", "Google Gemini"),
    ("ollama_cloud", "OLLAMA_API_KEY", "Ollama Cloud"),
    ("openai", "OPENAI_API_KEY", "OpenAI"),
    ("anthropic", "ANTHROPIC_API_KEY", "Anthropic (Claude)"),
]
```

Replace the provider-prompt loop and everything through the corpus-path loop in `run_interactive`:

```python
    saved = user_config.load()
    provider_order: list[str] = []
    for provider_id, env_var, label in PROVIDERS:
        key = reader.ask(f"API key for {label} (blank to skip): ").strip()
        if key:
            saved[env_var] = key
            provider_order.append(provider_id)

    while True:
```

with:

```python
    saved = user_config.load()
    provider_order: list[str] = []
    for provider_id, env_var, label in PROVIDERS:
        key = reader.ask(f"API key for {label} (blank to skip): ").strip()
        if key:
            saved[env_var] = key
            provider_order.append(provider_id)

    use_local = reader.ask(
        "Use a local Ollama server too (no API key, fully offline)? [y/N]: "
    ).strip().lower()
    if use_local == "y":
        provider_order.append("ollama_local")

    while True:
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_wizard.py -v`
Expected: all tests PASS.

---

### Task 3: Magic-byte file-type sniffing

**Files:**
- Modify: `resume_rag/extract.py`
- Test: `tests/test_extract.py`

**Interfaces:**
- Produces: `extract.sniff_kind(path: Path) -> str` returning one of `"pdf"`, `"docx"`, `"doc"`, `"txt"`, `"unknown"` — used by Task 5's rewritten `collect_docs()`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_extract.py`:

```python
from pathlib import Path

from resume_rag.extract import sniff_kind


def test_sniff_kind_pdf_by_content(tmp_path):
    f = tmp_path / "resume.pdf"
    f.write_bytes(b"%PDF-1.7\n%rest of a real pdf...")
    assert sniff_kind(f) == "pdf"


def test_sniff_kind_docx_mislabeled_as_pdf(tmp_path):
    # DOCX is a zip container: PK\x03\x04 magic bytes, regardless of extension.
    f = tmp_path / "resume.pdf"
    f.write_bytes(b"PK\x03\x04" + b"\x00" * 40)
    assert sniff_kind(f) == "docx"


def test_sniff_kind_legacy_doc_by_ole_header(tmp_path):
    f = tmp_path / "resume.pdf"
    f.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 40)
    assert sniff_kind(f) == "doc"


def test_sniff_kind_plain_text(tmp_path):
    f = tmp_path / "resume.txt"
    f.write_text("Jane Doe\nSoftware Engineer\n", encoding="utf-8")
    assert sniff_kind(f) == "txt"


def test_sniff_kind_unknown_binary(tmp_path):
    f = tmp_path / "mystery.bin"
    f.write_bytes(b"\x01\x02\x03\x04\x05\x06\x07\x08")
    assert sniff_kind(f) == "unknown"


def test_sniff_kind_empty_file(tmp_path):
    f = tmp_path / "empty.pdf"
    f.write_bytes(b"")
    assert sniff_kind(f) == "unknown"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_extract.py -v`
Expected: `ImportError: cannot import name 'sniff_kind' from 'resume_rag.extract'`

- [ ] **Step 3: Add `sniff_kind` to `resume_rag/extract.py`**

Immediately after the `file_fingerprint(...)` function, insert:

```python
def sniff_kind(path: Path) -> str:
    """Identify a document's real type from its bytes, never its extension.

    Real-world resume corpora routinely have files with the wrong extension
    (a DOCX saved as "resume.pdf" is common). Extension is only used as a
    last-resort fallback for plain text, which has no reliable magic bytes.
    """
    try:
        with path.open("rb") as f:
            head = f.read(8)
    except Exception:
        return "unknown"

    if not head:
        return "unknown"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        return "docx"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "doc"

    try:
        head.decode("utf-8")
        return "txt"
    except UnicodeDecodeError:
        pass
    try:
        head.decode("cp1252")
        if path.suffix.lower() == ".txt":
            return "txt"
    except Exception:
        pass
    return "unknown"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_extract.py -v`
Expected: all tests PASS.

---

### Task 4: DOCX extraction + legacy `.doc` best-effort salvage

**Files:**
- Modify: `resume_rag/extract.py`
- Modify: `pyproject.toml` (add `python-docx` to `dependencies`)
- Test: `tests/test_extract.py` (append)

**Interfaces:**
- Consumes: `extract.sniff_kind` (Task 3)
- Produces: `extract.extract_docx_text(path: Path) -> str`, `extract.extract_doc_text_best_effort(path: Path) -> str` — used by Task 5's rewritten `read_document()` in `ingest.py`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_extract.py`:

```python
def test_extract_docx_text_reads_paragraphs(tmp_path):
    from docx import Document  # python-docx

    from resume_rag.extract import extract_docx_text

    f = tmp_path / "resume.docx"
    doc = Document()
    doc.add_paragraph("Jane Doe")
    doc.add_paragraph("Senior Software Engineer, 8 years experience")
    doc.save(str(f))

    text = extract_docx_text(f)
    assert "Jane Doe" in text
    assert "Senior Software Engineer" in text


def test_extract_docx_text_reads_tables(tmp_path):
    from docx import Document

    from resume_rag.extract import extract_docx_text

    f = tmp_path / "resume_with_table.docx"
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skill"
    table.rows[0].cells[1].text = "Python"
    doc.save(str(f))

    text = extract_docx_text(f)
    assert "Python" in text


def test_extract_doc_text_best_effort_salvages_printable_runs(tmp_path):
    from resume_rag.extract import extract_doc_text_best_effort

    f = tmp_path / "legacy.doc"
    # Simulated legacy .doc: OLE header + binary noise + a run of real text
    # long enough to clear MIN_TEXT_CHARS, the way stray control bytes would
    # surround readable text in a real binary .doc stream.
    f.write_bytes(
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        + b"\x00\x01\x02\x03" * 10
        + b"Jane Doe Senior Software Engineer with eight years of experience in backend systems and distributed infrastructure."
        + b"\x00\x01\x02\x03" * 10
    )
    text = extract_doc_text_best_effort(f)
    assert "Jane Doe" in text
    assert "backend systems" in text


def test_extract_doc_text_best_effort_returns_empty_for_pure_noise(tmp_path):
    from resume_rag.extract import extract_doc_text_best_effort

    f = tmp_path / "corrupt.doc"
    f.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00\x01\x02\x03" * 20)
    text = extract_doc_text_best_effort(f)
    assert text == ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_extract.py -v -k "docx or best_effort"`
Expected: `ImportError` for `extract_docx_text` / `extract_doc_text_best_effort`, and `ModuleNotFoundError: No module named 'docx'` until Step 3's dependency install.

- [ ] **Step 3: Add `python-docx` to `pyproject.toml`**

In the `dependencies` list, add `"python-docx"` alongside the existing entries (`chromadb`, `sentence-transformers`, `torch`, `rank_bm25`, `requests`, `pymupdf`, `pypdf`, `python-dotenv`).

Run: `pip install python-docx`

- [ ] **Step 4: Add extraction functions to `resume_rag/extract.py`**

Immediately after `extract_pdf_text(...)`, insert:

```python
def extract_docx_text(path: Path) -> str:
    try:
        from docx import Document

        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text)
        text = "\n".join(parts).strip()
        if len(text) >= config.MIN_TEXT_CHARS:
            return _normalize(text)
    except Exception:
        pass
    return ""


def extract_doc_text_best_effort(path: Path) -> str:
    """Legacy binary .doc has no maintained pure-Python parser. Salvage runs of
    printable ASCII from the OLE byte stream — crude, but recovers enough for
    search on most real-world files. Genuinely corrupt/unreadable files return "".
    """
    try:
        raw = path.read_bytes()
    except Exception:
        return ""

    runs: list[str] = []
    current: list[str] = []
    for byte in raw:
        ch = chr(byte)
        if 32 <= byte < 127 or ch in "\n\t":
            current.append(ch)
        else:
            if len(current) >= 4:
                runs.append("".join(current))
            current = []
    if len(current) >= 4:
        runs.append("".join(current))

    text = "\n".join(r.strip() for r in runs if r.strip()).strip()
    text = re.sub(r"\s{2,}", " ", text)
    if len(text) >= config.MIN_TEXT_CHARS:
        return _normalize(text)
    return ""
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_extract.py -v`
Expected: all tests PASS.

---

### Task 5: `collect_docs()` — recursive, magic-byte-routed, flat-folder-aware

**Files:**
- Modify: `resume_rag/ingest.py:64-80` (`collect_docs`, `read_document`)
- Modify: `resume_rag/extract.py:13-24` (`discover_role_folders`)
- Test: `tests/test_extract.py` (append), `tests/test_ingest_collect.py` (new)

**Interfaces:**
- Consumes: `extract.sniff_kind`, `extract.extract_docx_text`, `extract.extract_doc_text_best_effort` (Tasks 3-4)
- Produces: `discover_role_folders(root)` now also returns `[root]` itself (as an implicit single folder) when `root` directly contains resume-like files and has no qualifying subfolders. `collect_docs(folders)` now returns `list[tuple[Path, str, str]]` where the third element is the *sniffed* kind (`"pdf"|"docx"|"doc"|"txt"`), not the extension, and it recurses into subfolders of each role folder.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_extract.py`:

```python
def test_discover_role_folders_finds_pdf_subfolders(tmp_path):
    from resume_rag.extract import discover_role_folders

    role = tmp_path / "Engineering"
    role.mkdir()
    (role / "a.pdf").write_bytes(b"%PDF-1.4 x")
    result = discover_role_folders(tmp_path)
    assert role in result


def test_discover_role_folders_flat_layout_returns_root_itself(tmp_path):
    from resume_rag.extract import discover_role_folders

    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 x")
    (tmp_path / "b.docx").write_bytes(b"PK\x03\x04" + b"\x00" * 20)
    result = discover_role_folders(tmp_path)
    assert result == [tmp_path]


def test_discover_role_folders_empty_root_returns_nothing(tmp_path):
    from resume_rag.extract import discover_role_folders

    assert discover_role_folders(tmp_path) == []
```

Create `tests/test_ingest_collect.py`:

```python
from resume_rag.ingest import collect_docs


def test_collect_docs_routes_mislabeled_docx_by_content(tmp_path):
    role = tmp_path / "Sales"
    role.mkdir()
    fake = role / "resume.pdf"  # named .pdf, actually a docx zip
    fake.write_bytes(b"PK\x03\x04" + b"\x00" * 40)

    docs = collect_docs([role])
    assert len(docs) == 1
    path, folder_name, kind = docs[0]
    assert path == fake
    assert folder_name == "Sales"
    assert kind == "docx"


def test_collect_docs_recurses_into_subfolders(tmp_path):
    role = tmp_path / "Ops"
    role.mkdir()
    nested = role / "batch_2026"
    nested.mkdir()
    (nested / "resume.pdf").write_bytes(b"%PDF-1.4 x")

    docs = collect_docs([role])
    assert len(docs) == 1
    assert docs[0][0].name == "resume.pdf"


def test_collect_docs_skips_interview_and_template_txt(tmp_path):
    role = tmp_path / "Product"
    role.mkdir()
    (role / "interview_notes.txt").write_text("skip me", encoding="utf-8")
    (role / "cover_template.txt").write_text("skip me too", "utf-8")
    (role / "resume.txt").write_text("Jane Doe, Product Manager", encoding="utf-8")

    docs = collect_docs([role])
    names = {p.name for p, _f, _k in docs}
    assert names == {"resume.txt"}


def test_collect_docs_skips_unknown_binary_files(tmp_path):
    role = tmp_path / "Finance"
    role.mkdir()
    (role / "notes.bin").write_bytes(b"\x01\x02\x03\x04")

    docs = collect_docs([role])
    assert docs == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_extract.py tests/test_ingest_collect.py -v -k "discover_role_folders or collect_docs"`
Expected: flat-layout and recursion tests FAIL against the current extension-only, top-level-only implementation (mislabeled-docx test finds 0 docs instead of 1; recursion test finds 0 docs instead of 1; flat-layout test returns `[]` instead of `[tmp_path]`).

- [ ] **Step 3: Rewrite `discover_role_folders` in `resume_rag/extract.py`**

Replace:

```python
def discover_role_folders(root: Path | None = None) -> list[Path]:
    root = root or config.RESUMES_ROOT
    folders: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if p.name in config.SKIP_DIRS or p.name.startswith("."):
            continue
        # role folder if it has PDFs (now or nested extracted_text)
        if any(p.glob("*.pdf")) or any(p.glob("**/*.pdf")):
            folders.append(p)
    return folders
```

with:

```python
def _has_resume_like_files(folder: Path) -> bool:
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".pdf", ".docx", ".doc", ".txt"}:
            return True
    return False


def discover_role_folders(root: Path | None = None) -> list[Path]:
    root = root or config.RESUMES_ROOT
    folders: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if p.name in config.SKIP_DIRS or p.name.startswith("."):
            continue
        if _has_resume_like_files(p):
            folders.append(p)
    if folders:
        return folders
    # Flat layout: no qualifying subfolders, but the root itself has resumes
    # directly inside it. Treat the root as one implicit role folder instead
    # of silently returning zero results.
    if _has_resume_like_files(root):
        return [root]
    return []
```

- [ ] **Step 4: Rewrite `collect_docs` and `read_document` in `resume_rag/ingest.py`**

Replace:

```python
def collect_docs(folders: list[Path]) -> list[tuple[Path, str, str]]:
    out: list[tuple[Path, str, str]] = []
    for folder in folders:
        for pdf in sorted(folder.glob("*.pdf")):
            out.append((pdf, folder.name, "pdf"))
        for txt in sorted(folder.glob("*.txt")):
            low = txt.name.lower()
            if low.startswith("interview_") or low.endswith("_template.txt"):
                continue
            out.append((txt, folder.name, "txt"))
    return out


def read_document(path: Path, kind: str) -> str:
    if kind == "pdf":
        return extract_pdf_text(path)
    return extract_text_file(path)
```

with:

```python
def collect_docs(folders: list[Path]) -> list[tuple[Path, str, str]]:
    from .extract import sniff_kind

    out: list[tuple[Path, str, str]] = []
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            low = path.name.lower()
            if low.startswith("interview_") or low.endswith("_template.txt"):
                continue
            kind = sniff_kind(path)
            if kind == "unknown":
                continue
            out.append((path, folder.name, kind))
    return out


def read_document(path: Path, kind: str) -> str:
    from .extract import extract_doc_text_best_effort, extract_docx_text

    if kind == "pdf":
        return extract_pdf_text(path)
    if kind == "docx":
        return extract_docx_text(path)
    if kind == "doc":
        return extract_doc_text_best_effort(path)
    return extract_text_file(path)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_extract.py tests/test_ingest_collect.py -v`
Expected: all tests PASS.

---

### Task 6: Explicit reporting for files with no extractable text

**Files:**
- Modify: `resume_rag/ingest.py` (the summary block near the end of `main()`)

**Interfaces:**
- Consumes: the existing `empty` counter already incremented at `resume_rag/ingest.py` where `len(text) < config.MIN_TEXT_CHARS`.
- Produces: no signature change — this is a wording fix in the printed/panel summary only.

**Context:** The `empty` count is already tracked correctly (Task 5 didn't touch this logic). The only gap is that the final summary shows a bare number with no explanation of what it means, so a user with scanned-image PDFs gets no signal that OCR is the reason those candidates never show up in search.

- [ ] **Step 1: Edit the summary block**

Replace:

```python
    summary = (
        f"new: {indexed}   updated: {updated}   skipped: {skipped}\n"
        f"empty: {empty}   errors: {errors}\n"
        f"chunks: {report['collection_count']}   people: {report['people']}   "
        f"with_email: {report['people_with_email']}\n"
        f"suppress emails: {report['suppress_count']}\n"
        f"index: {config.CHROMA_DIR}\n"
        f"chat: python -m resume_rag.chat"
    )
```

with:

```python
    empty_note = (
        f"empty: {empty}"
        + (f"  ({empty} file(s) had no extractable text — likely scanned images with no"
           " text layer; see last_ingest_report.json for the list)" if empty else "")
    )
    summary = (
        f"new: {indexed}   updated: {updated}   skipped: {skipped}\n"
        f"{empty_note}   errors: {errors}\n"
        f"chunks: {report['collection_count']}   people: {report['people']}   "
        f"with_email: {report['people_with_email']}\n"
        f"suppress emails: {report['suppress_count']}\n"
        f"index: {config.CHROMA_DIR}\n"
        f"chat: modern-recruiter chat"
    )
```

- [ ] **Step 2: Verify manually**

Run (PowerShell):
```
$d = "$env:TEMP\mr_empty_pdf_test"
New-Item -ItemType Directory -Force "$d\Engineering" | Out-Null
[System.IO.File]::WriteAllBytes("$d\Engineering\scan.pdf", [byte[]](0x25,0x50,0x44,0x46,0x2d,0x31,0x2e,0x34))
python -m resume_rag.ingest --corpus $d
```
Expected: summary includes `empty: 1  (1 file(s) had no extractable text — likely scanned images...)`.

- [ ] **Step 3: Full regression check**

Run: `pytest tests/ -v`
Expected: every test from Plan 1 and Plan 2 PASSes.

- [ ] **Step 4: Mark task complete**

No git commit (Global Constraints — no `.git` yet). Confirm all checkboxes above are checked and `pytest tests/ -v` is green, then move to Plan 3.
