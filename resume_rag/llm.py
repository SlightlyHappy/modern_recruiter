"""Remote free LLM clients: OpenRouter → Gemini → Ollama Cloud; Gemini embeddings."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import requests

from . import config


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path, data) -> None:
    try:
        config.RAG_HOME.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        pass


def get_last_good_model() -> tuple[str, str] | None:
    """(provider, model) that answered most recently, if any."""
    rec = _read_json(config.LAST_GOOD_MODEL_PATH, {}) or {}
    p, m = rec.get("provider"), rec.get("model")
    return (p, m) if p and m else None


def set_last_good_model(provider: str, model: str) -> None:
    _write_json(config.LAST_GOOD_MODEL_PATH, {"provider": provider, "model": model, "ts": time.time()})


def list_openrouter_free_chat(force_refresh: bool = False) -> list[str]:
    """Curated seeds first, then live free models — cached to disk with a TTL.

    The previous version hit /models on every single question with a 45s timeout,
    which added a full round-trip to the latency of every answer.
    """
    ordered = list(config.OPENROUTER_FREE_CHAT)
    if not config.OPENROUTER_API_KEY:
        return ordered

    cache = _read_json(config.MODEL_LIST_CACHE, {}) or {}
    fresh = (time.time() - float(cache.get("ts") or 0)) < config.MODEL_LIST_TTL_S
    if fresh and not force_refresh and cache.get("models"):
        discovered = list(cache["models"])
    else:
        discovered = []
        try:
            r = requests.get(
                f"{config.OPENROUTER_BASE}/models",
                headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
                timeout=20,
            )
            r.raise_for_status()
            for m in r.json().get("data") or []:
                mid = m.get("id") or ""
                if not mid.endswith(":free"):
                    continue
                low = mid.lower()
                if any(
                    x in low
                    for x in ("embed", "whisper", "tts", "vision", "lyria", "moderation")
                ):
                    continue
                discovered.append(mid)
            _write_json(config.MODEL_LIST_CACHE, {"ts": time.time(), "models": discovered})
        except Exception:
            discovered = list(cache.get("models") or [])

    # Seeds that no longer exist upstream are dropped, so we stop paying for
    # round-trips to dead model ids.
    if discovered:
        live = set(discovered)
        ordered = [m for m in ordered if m in live]
        seen = set(ordered)
        for mid in discovered:
            if mid not in seen:
                ordered.append(mid)
                seen.add(mid)
    return ordered


def chat_openrouter(model: str, system: str, user: str, timeout: int = 120) -> str:
    if not config.OPENROUTER_API_KEY:
        raise RuntimeError("openrouter_no_key")
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/slightlyhappy/modern-recruiter",
        "X-Title": "Modern Recruiter",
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
        f"{config.OPENROUTER_BASE}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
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


def _extract_gemini_text(data: dict[str, Any]) -> str:
    cands = data.get("candidates") or []
    if not cands:
        pf = data.get("promptFeedback") or {}
        raise RuntimeError(f"gemini_no_candidates:{pf}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts: list[str] = []
    for p in parts:
        t = p.get("text")
        if t:
            texts.append(t)
    text = "\n".join(texts).strip()
    if not text:
        fr = cands[0].get("finishReason")
        raise RuntimeError(f"gemini_empty:{fr}")
    return text


def chat_gemini(model: str, system: str, user: str, timeout: int = 180) -> str:
    if not config.GOOGLE_API_KEY:
        raise RuntimeError("gemini_no_key")
    mid = model if model.startswith("models/") else f"models/{model}"
    url = f"{config.GEMINI_API_BASE}/{mid}:generateContent"
    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0.15,
            "maxOutputTokens": 4096,
        },
    }
    r = requests.post(
        url,
        params={"key": config.GOOGLE_API_KEY},
        json=payload,
        timeout=timeout,
    )
    if r.status_code == 429:
        raise RuntimeError(f"rate_limited_gemini:{model}")
    if r.status_code >= 400:
        raise RuntimeError(f"http_{r.status_code}:gemini:{model}:{r.text[:220]}")
    return _extract_gemini_text(r.json())


def chat_ollama_cloud(model: str, system: str, user: str, timeout: int = 180) -> str:
    headers = {"Content-Type": "application/json"}
    if config.OLLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {config.OLLAMA_API_KEY}"
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0.15},
    }
    r = requests.post(
        f"{config.OLLAMA_CLOUD_BASE}/api/chat",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    if r.status_code == 429:
        raise RuntimeError(f"rate_limited_ollama:{model}")
    if r.status_code == 401:
        raise RuntimeError("ollama_unauthorized: set OLLAMA_API_KEY")
    if r.status_code >= 400:
        raise RuntimeError(f"http_{r.status_code}:ollama:{model}:{r.text[:220]}")
    data = r.json()
    content = (data.get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError(f"empty_ollama:{model}")
    return content.strip()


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


def chat_with_failover(system: str, user: str) -> tuple[str, str]:
    """
    Try last-known-good, then OpenRouter free → Gemini → Ollama Cloud.
    Returns (answer, model_label).
    """
    errors: list[str] = []
    for provider, model in _candidate_chain():
        try:
            ans = _call(provider, model, system, user)
            set_last_good_model(provider, model)
            return ans, f"{provider}:{model}"
        except Exception as exc:
            errors.append(f"{provider}:{model}: {str(exc)[:140]}")
            if "rate_limited" in str(exc):
                time.sleep(1.2)
            continue

    raise RuntimeError("All free remote models failed:\n" + "\n".join(errors[:12]))


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def _stream_openrouter(model: str, system: str, user: str, timeout: int = 180):
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/slightlyhappy/modern-recruiter",
        "X-Title": "Modern Recruiter",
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
        f"{config.OPENROUTER_BASE}/chat/completions",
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


def _stream_gemini(model: str, system: str, user: str, timeout: int = 180):
    mid = model if model.startswith("models/") else f"models/{model}"
    url = f"{config.GEMINI_API_BASE}/{mid}:streamGenerateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 4096},
    }
    with requests.post(
        url,
        params={"key": config.GOOGLE_API_KEY, "alt": "sse"},
        json=payload,
        timeout=timeout,
        stream=True,
    ) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"http_{r.status_code}:gemini:{model}:{r.text[:200]}")
        got = False
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            try:
                obj = json.loads(raw[5:].strip())
            except Exception:
                continue
            for cand in obj.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    piece = part.get("text") or ""
                    if piece:
                        got = True
                        yield piece
        if not got:
            raise RuntimeError(f"gemini_empty_stream:{model}")


def _stream_ollama(model: str, system: str, user: str, timeout: int = 180):
    headers = {"Content-Type": "application/json"}
    if config.OLLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {config.OLLAMA_API_KEY}"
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
        f"{config.OLLAMA_CLOUD_BASE}/api/chat",
        headers=headers,
        json=payload,
        timeout=timeout,
        stream=True,
    ) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"http_{r.status_code}:ollama:{model}:{r.text[:200]}")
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
            raise RuntimeError(f"empty_ollama_stream:{model}")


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


_STREAMERS = {
    "openrouter": _stream_openrouter,
    "gemini": _stream_gemini,
    "ollama_cloud": _stream_ollama,
    "openai": _stream_openai,
    "anthropic": _stream_anthropic,
    "ollama_local": _stream_ollama_local,
}


def stream_with_failover(system: str, user: str):
    """Yield ('token', text) chunks, then a final ('model', label).

    Falls through the same provider chain as chat_with_failover. A provider that
    fails *before* emitting any token is retried on the next candidate; one that
    dies mid-stream surfaces the error rather than silently truncating.
    """
    errors: list[str] = []
    for provider, model in _candidate_chain():
        streamer = _STREAMERS.get(provider)
        if streamer is None:
            continue
        emitted = False
        try:
            for piece in streamer(model, system, user):
                emitted = True
                yield ("token", piece)
            set_last_good_model(provider, model)
            yield ("model", f"{provider}:{model}")
            return
        except Exception as exc:
            if emitted:
                raise RuntimeError(f"stream_broken:{provider}:{model}: {exc}") from exc
            errors.append(f"{provider}:{model}: {str(exc)[:140]}")
            if "rate_limited" in str(exc):
                time.sleep(1.2)
            continue

    raise RuntimeError("All streaming models failed:\n" + "\n".join(errors[:12]))


def _l2_normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def gemini_embed(
    texts: list[str],
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Embed via Gemini embedContent (free-tier AI Studio key)."""
    if not config.GOOGLE_API_KEY:
        raise RuntimeError("gemini_no_key")
    model = model or config.GEMINI_EMBED_MODEL
    mid = model if model.startswith("models/") else f"models/{model}"
    url = f"{config.GEMINI_API_BASE}/{mid}:embedContent"
    vectors: list[list[float]] = []
    for text in texts:
        # keep under model input limits; truncate very long chunks
        chunk = text if len(text) <= 8000 else text[:8000]
        payload = {
            "model": mid,
            "content": {"parts": [{"text": chunk}]},
            "taskType": task_type,
        }
        last_err: Exception | None = None
        for attempt in range(5):
            r = requests.post(
                url,
                params={"key": config.GOOGLE_API_KEY},
                json=payload,
                timeout=120,
            )
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                last_err = RuntimeError(f"rate_limited_gemini_embed:{r.text[:120]}")
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"gemini_embed_fail:{r.status_code}:{r.text[:200]}")
            data = r.json()
            values = (data.get("embedding") or {}).get("values")
            if not values:
                raise RuntimeError(f"gemini_embed_bad:{json.dumps(data)[:200]}")
            vectors.append(_l2_normalize([float(x) for x in values]))
            last_err = None
            break
        if last_err is not None:
            raise last_err
        # mild pacing for free tier
        time.sleep(0.05)
    return vectors
