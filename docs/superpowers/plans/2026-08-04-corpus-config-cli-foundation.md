# Corpus Config & CLI Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the package resolve its corpus (resume folder) from explicit input instead of its own install location, and give it one console command (`modern-recruiter`) with subcommands, so it can be installed and run from anywhere.

**Architecture:** `resume_rag/config.py` changes from eagerly computing `RESUMES_ROOT` at import time (relative to the package's own path on disk) to a `configure()` function that resolves it lazily via a priority chain (`--corpus` flag > `RESUME_CORPUS` env > `~/.modern-recruiter/config.json` > unresolved) and re-derives every path that hangs off it. Every existing consumer already does `from . import config` / `from resume_rag import config` (never `from .config import RAG_HOME`), so reassigning module globals inside `configure()` is safe everywhere without touching those call sites. A new `agent_resume/main.py` becomes the single `modern-recruiter` entry point, funneling every subcommand through corpus resolution (running the init wizard inline if nothing resolves) before dispatching to the existing `resume_rag.ingest` / `resume_rag.chat` / `agent_resume.mcp_server` / `agent_resume.http_server` mains, which keep working unchanged as direct `python -m` invocations too.

**Tech Stack:** Python 3.10+, pytest, argparse, python-dotenv (optional, already a soft dependency).

## Global Constraints

- **No git operations of any kind during this plan.** This repository has no `.git` directory, deliberately (HANDOFF.txt hard rule 3: "Initialise git only when the verification gate passes"). Do not run `git init`, `git add`, or `git commit` at any point in this plan. Task steps that would normally end in a commit end in a plain verification checkbox instead. `git init` + the one real commit happens only in Plan 4's final task, after the full HANDOFF.txt verification gate passes.
- **No candidate data, ever.** Never read from, write to, or reference `D:\DocumentsV2.1\WorkRelated\Resumes`. All test fixtures are synthetic and created fresh by these plans.
- **No secrets in the repo.** API keys live only in `~/.modern-recruiter/config.json`, written with best-effort `0600` permissions, never in code, tests, or example configs.
- Module names `resume_rag` and `agent_resume` are kept as-is — do not rename.
- Distribution/console command name: `modern-recruiter`.
- No backwards-compat shims: the six existing console scripts (`resume-chat`, `resume-ingest`, `resume-eval`, `resume-agent`, `resume-mcp`, `resume-http`) are dropped outright, not aliased.
- Python >=3.10 (target 3.10/3.11/3.12).

---

### Task 1: Global user config store + corpus resolution

**Files:**
- Create: `resume_rag/user_config.py`
- Modify: `resume_rag/config.py` (full rewrite of the path-resolution section, lines 1-196)
- Test: `tests/test_user_config.py`
- Test: `tests/test_config_resolution.py`

**Interfaces:**
- Produces: `user_config.global_config_dir() -> Path`, `user_config.global_config_path() -> Path`, `user_config.load() -> dict`, `user_config.save(data: dict) -> None`
- Produces: `config.resolve_corpus_root(cli_arg: str | None = None) -> Path | None` (pure, no side effects)
- Produces: `config.configure(corpus_root: str | Path | None = None) -> Path | None` (resolves + reassigns every derived path global; returns the resolved root or `None`)
- Produces: `config.require_corpus_root() -> Path` (raises `RuntimeError` if unresolved)
- Produces module globals (all `Path | None` until `configure()` resolves a root): `RESUMES_ROOT`, `RAG_HOME`, `CHROMA_DIR`, `MANIFEST_PATH`, `CONTACTS_PATH`, `PERSONS_PATH`, `BM25_PATH`, `SUPPRESS_PATH`, `LAST_INGEST_REPORT`, `DECISIONS_PATH`, `NOTES_PATH`, `MANDATES_PATH`, `LOCAL_BLOCKLIST_PATH`, `JOBS_DIR`, `EXPORT_DIR`, `MODEL_LIST_CACHE`, `LAST_GOOD_MODEL_PATH`, `EMBED_CACHE_PATH`, `LEGACY_EMBED_CACHE_PATHS`
- Consumes: nothing from earlier tasks (this is the foundation).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_user_config.py`:

```python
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
```

Create `tests/test_config_resolution.py`:

```python
import pytest

from resume_rag import config


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch, tmp_path):
    monkeypatch.delenv("RESUME_CORPUS", raising=False)
    monkeypatch.delenv("RESUME_RAG_HOME", raising=False)
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home" / ".modern-recruiter"))
    yield
    config.configure(corpus_root=None)  # reset shared module state after every test


def test_cli_flag_wins_over_everything(monkeypatch, tmp_path):
    monkeypatch.setenv("RESUME_CORPUS", str(tmp_path / "env_corpus"))
    cli_dir = tmp_path / "cli_corpus"
    cli_dir.mkdir()
    result = config.resolve_corpus_root(cli_arg=str(cli_dir))
    assert result == cli_dir.resolve()


def test_env_var_wins_over_saved_config(monkeypatch, tmp_path):
    from resume_rag import user_config

    saved_dir = tmp_path / "saved_corpus"
    saved_dir.mkdir()
    user_config.save({"corpus_path": str(saved_dir)})

    env_dir = tmp_path / "env_corpus"
    env_dir.mkdir()
    monkeypatch.setenv("RESUME_CORPUS", str(env_dir))

    assert config.resolve_corpus_root() == env_dir.resolve()


def test_saved_config_used_when_no_flag_or_env(tmp_path):
    from resume_rag import user_config

    saved_dir = tmp_path / "saved_corpus"
    saved_dir.mkdir()
    user_config.save({"corpus_path": str(saved_dir)})

    assert config.resolve_corpus_root() == saved_dir.resolve()


def test_returns_none_when_nothing_resolves():
    assert config.resolve_corpus_root() is None


def test_configure_sets_rag_home_inside_corpus(tmp_path):
    corpus = tmp_path / "my_resumes"
    corpus.mkdir()
    config.configure(corpus_root=corpus)
    assert config.RESUMES_ROOT == corpus.resolve()
    assert config.RAG_HOME == corpus.resolve() / ".modern-recruiter"
    assert config.CHROMA_DIR == config.RAG_HOME / "chroma"
    assert config.EXPORT_DIR == config.RAG_HOME / "exports"
    assert config.LOCAL_BLOCKLIST_PATH == config.RAG_HOME / "local_blocklist.txt"


def test_configure_with_no_corpus_leaves_paths_none():
    config.configure(corpus_root=None)
    assert config.RESUMES_ROOT is None
    assert config.RAG_HOME is None
    assert config.CHROMA_DIR is None


def test_require_corpus_root_raises_when_unset():
    config.configure(corpus_root=None)
    with pytest.raises(RuntimeError, match="no corpus"):
        config.require_corpus_root()


def test_require_corpus_root_returns_path_when_set(tmp_path):
    corpus = tmp_path / "resumes"
    corpus.mkdir()
    config.configure(corpus_root=corpus)
    assert config.require_corpus_root() == corpus.resolve()


def test_resume_rag_home_env_overrides_derived_home(monkeypatch, tmp_path):
    corpus = tmp_path / "resumes"
    corpus.mkdir()
    forced = tmp_path / "custom_rag_home"
    monkeypatch.setenv("RESUME_RAG_HOME", str(forced))
    config.configure(corpus_root=corpus)
    assert config.RAG_HOME == forced
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pip install pytest && pytest tests/test_user_config.py tests/test_config_resolution.py -v`
Expected: `ModuleNotFoundError: No module named 'resume_rag.user_config'` (or `AttributeError` on `config.configure`/`config.resolve_corpus_root` once `user_config` import succeeds).

- [ ] **Step 3: Create `resume_rag/user_config.py`**

```python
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
```

- [ ] **Step 4: Rewrite `resume_rag/config.py`**

Replace the entire file with:

```python
"""Resume RAG configuration — hybrid stack, local/GPU embeds, remote chat.

RESUMES_ROOT (the corpus folder) is resolved lazily by configure(), never
inferred from where this package is installed. Priority: an explicit
corpus_root argument > RESUME_CORPUS env var > ~/.modern-recruiter/config.json
> unresolved (None) until something calls configure() with a value.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from . import user_config

PACKAGE_DIR = Path(__file__).resolve().parent
AI_ROOT = PACKAGE_DIR.parent  # editable-install root; PYTHONPATH bookkeeping only

EVAL_SET_PATH = PACKAGE_DIR / "eval_set.json"  # ships with the package, not corpus-dependent

RESUMES_ROOT: Path | None = None
RAG_HOME: Path | None = None
CHROMA_DIR: Path | None = None
MANIFEST_PATH: Path | None = None
CONTACTS_PATH: Path | None = None
PERSONS_PATH: Path | None = None
BM25_PATH: Path | None = None
SUPPRESS_PATH: Path | None = None
LAST_INGEST_REPORT: Path | None = None
DECISIONS_PATH: Path | None = None
NOTES_PATH: Path | None = None
MANDATES_PATH: Path | None = None
LOCAL_BLOCKLIST_PATH: Path | None = None
JOBS_DIR: Path | None = None
EXPORT_DIR: Path | None = None
MODEL_LIST_CACHE: Path | None = None
LAST_GOOD_MODEL_PATH: Path | None = None
EMBED_CACHE_PATH: Path | None = None
LEGACY_EMBED_CACHE_PATHS: list[Path] = []

MODEL_LIST_TTL_S = 6 * 3600

SKIP_DIRS = {
    ".git",
    ".modern-recruiter",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
}

MIN_TEXT_CHARS = 80
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

TOP_K = 8
HYBRID_DENSE_K = 40
HYBRID_SPARSE_K = 40
RERANK_POOL = 50
MAX_CHUNKS_PER_PERSON = 2

# Cross-encoder re-ranker. bge-reranker-base is a large quality jump over
# ms-marco-MiniLM and fits comfortably next to bge-base on an 8GB GPU.
CROSS_ENCODER_MODEL = os.environ.get("CROSS_ENCODER_MODEL", "BAAI/bge-reranker-base")
USE_CROSS_ENCODER = os.environ.get("USE_CROSS_ENCODER", "1") not in {"0", "false", "False"}

# Remote chat APIs
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY") or ""
OPENROUTER_BASE = "https://openrouter.ai/api/v1"

GOOGLE_API_KEY = (
    os.environ.get("GOOGLE_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
    or os.environ.get("GOOGLE_AI_API_KEY")
    or ""
)
GEMINI_API_BASE = os.environ.get(
    "GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"
).rstrip("/")

OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY") or os.environ.get("OLLAMA_CLOUD_API_KEY") or ""
OLLAMA_CLOUD_BASE = os.environ.get("OLLAMA_CLOUD_BASE", "https://ollama.com").rstrip("/")

OPENROUTER_FREE_CHAT = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "openai/gpt-oss-20b:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "deepseek/deepseek-chat-v3.1:free",
]

GEMINI_CHAT = [
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
]

OLLAMA_CLOUD_CHAT = [
    "gpt-oss:20b",
    "gpt-oss:120b",
    "qwen3-coder:480b",
    "deepseek-v3.1:671b",
]

GEMINI_EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "text-embedding-004")

# --- Local / GPU embeddings ---
ST_EMBED_MODEL = os.environ.get(
    "RESUME_EMBED_MODEL",
    os.environ.get("ST_EMBED_MODEL", "BAAI/bge-base-en-v1.5"),
)
EMBED_DEVICE = os.environ.get("RESUME_EMBED_DEVICE", "auto").lower()
EMBED_BATCH_SIZE = int(os.environ.get("RESUME_EMBED_BATCH", "64"))
_EMBED_QUERY_PREFIX = os.environ.get("RESUME_EMBED_QUERY_PREFIX")
_EMBED_DOC_PREFIX = os.environ.get("RESUME_EMBED_DOC_PREFIX")


def embed_prefixes() -> tuple[str, str]:
    """Return (query_prefix, doc_prefix) for the active model."""
    if _EMBED_QUERY_PREFIX is not None or _EMBED_DOC_PREFIX is not None:
        return (_EMBED_QUERY_PREFIX or "", _EMBED_DOC_PREFIX or "")
    mid = ST_EMBED_MODEL.lower()
    if "bge" in mid:
        return ("Represent this sentence for searching relevant passages: ", "")
    if "e5" in mid:
        return ("query: ", "passage: ")
    if "nomic" in mid:
        return ("search_query: ", "search_document: ")
    return ("", "")


def embed_model_slug() -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", ST_EMBED_MODEL)[:80]


COLLECTION_NAME = "resumes"


def resolve_corpus_root(cli_arg: str | None = None) -> Path | None:
    """Pure resolution, no side effects: cli_arg > RESUME_CORPUS env > saved config."""
    if cli_arg:
        return Path(cli_arg).expanduser().resolve()
    env = os.environ.get("RESUME_CORPUS", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    saved = (user_config.load().get("corpus_path") or "").strip()
    if saved:
        return Path(saved).expanduser().resolve()
    return None


def _load_env_files(root: Path | None) -> None:
    candidates: list[Path] = []
    if root is not None:
        candidates.append(root / ".env")
    candidates.append(user_config.global_config_dir() / ".env")
    candidates.append(Path.cwd() / ".env")
    try:
        from dotenv import load_dotenv

        for path in candidates:
            load_dotenv(path, override=False)
    except ImportError:
        for path in candidates:
            _load_env_file_manual(path)


def _load_env_file_manual(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def configure(corpus_root: str | Path | None = None) -> Path | None:
    """(Re)resolve the corpus root and every path derived from it. Safe to call repeatedly."""
    global RESUMES_ROOT, RAG_HOME, CHROMA_DIR, MANIFEST_PATH, CONTACTS_PATH, PERSONS_PATH
    global BM25_PATH, SUPPRESS_PATH, LAST_INGEST_REPORT, DECISIONS_PATH, NOTES_PATH
    global MANDATES_PATH, LOCAL_BLOCKLIST_PATH, JOBS_DIR, EXPORT_DIR, MODEL_LIST_CACHE
    global LAST_GOOD_MODEL_PATH, EMBED_CACHE_PATH, LEGACY_EMBED_CACHE_PATHS

    resolved = Path(corpus_root).expanduser().resolve() if corpus_root else resolve_corpus_root()
    RESUMES_ROOT = resolved
    _load_env_files(resolved)

    if resolved is None:
        RAG_HOME = CHROMA_DIR = MANIFEST_PATH = CONTACTS_PATH = PERSONS_PATH = None
        BM25_PATH = SUPPRESS_PATH = LAST_INGEST_REPORT = DECISIONS_PATH = NOTES_PATH = None
        MANDATES_PATH = LOCAL_BLOCKLIST_PATH = JOBS_DIR = EXPORT_DIR = None
        MODEL_LIST_CACHE = LAST_GOOD_MODEL_PATH = EMBED_CACHE_PATH = None
        LEGACY_EMBED_CACHE_PATHS = []
        return None

    forced_home = os.environ.get("RESUME_RAG_HOME", "").strip()
    RAG_HOME = Path(forced_home) if forced_home else (resolved / ".modern-recruiter")
    CHROMA_DIR = RAG_HOME / "chroma"
    MANIFEST_PATH = RAG_HOME / "manifest.json"
    CONTACTS_PATH = RAG_HOME / "contacts.json"
    PERSONS_PATH = RAG_HOME / "persons.json"
    BM25_PATH = RAG_HOME / "bm25.json"
    SUPPRESS_PATH = RAG_HOME / "suppress.json"
    LAST_INGEST_REPORT = RAG_HOME / "last_ingest_report.json"
    DECISIONS_PATH = RAG_HOME / "decisions.jsonl"
    NOTES_PATH = RAG_HOME / "notes.jsonl"
    MANDATES_PATH = RAG_HOME / "mandates.json"
    LOCAL_BLOCKLIST_PATH = RAG_HOME / "local_blocklist.txt"
    JOBS_DIR = RAG_HOME / "jobs"
    EXPORT_DIR = RAG_HOME / "exports"
    MODEL_LIST_CACHE = RAG_HOME / "openrouter_models.json"
    LAST_GOOD_MODEL_PATH = RAG_HOME / "last_good_model.json"
    EMBED_CACHE_PATH = RAG_HOME / f"embed_cache_{embed_model_slug()}.sqlite"
    LEGACY_EMBED_CACHE_PATHS = [
        RAG_HOME / "embed_cache.json",
        RAG_HOME / f"embed_cache_{embed_model_slug()}.json",
    ]
    return RESUMES_ROOT


def require_corpus_root() -> Path:
    if RESUMES_ROOT is None:
        raise RuntimeError(
            "no corpus configured — pass --corpus, set RESUME_CORPUS, or run "
            "`modern-recruiter init`"
        )
    return RESUMES_ROOT


# Resolve once at import time from env/global-config only (no CLI flag, no prompt) so
# plain `import resume_rag.config` keeps working for library and test usage. The CLI
# dispatcher (Task 6) calls configure(corpus_root=...) again once it has parsed --corpus.
configure()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_user_config.py tests/test_config_resolution.py -v`
Expected: all tests PASS.

- [ ] **Step 6: Verify no other module breaks on import**

Run: `python -c "import resume_rag.config; import resume_rag.extract; import resume_rag.ingest; import resume_rag.chat; import resume_rag.suppress; import agent_resume.api; import agent_resume.jobs; print('ok')"`
Expected: prints `ok` with no traceback (confirms nothing else does `from .config import <name>` and nothing crashes just because `RESUMES_ROOT` is `None` at import time).

---

### Task 2: `suppress.py` — drop the origin-specific outreach source

**Files:**
- Modify: `resume_rag/suppress.py`
- Test: `tests/test_suppress.py`

**Interfaces:**
- Consumes: `config.LOCAL_BLOCKLIST_PATH` (from Task 1)
- Produces: `suppress.load_suppress() -> dict` unchanged signature, no longer reads `OUTREACH_DIR`/`BLOCKLIST_FILE` (those globals no longer exist on `config`).

- [ ] **Step 1: Read the current file to find every OUTREACH_DIR/BLOCKLIST_FILE reference**

Run: `python -c "import pathlib,re; t=pathlib.Path('resume_rag/suppress.py').read_text(); [print(i+1,l) for i,l in enumerate(t.splitlines()) if 'OUTREACH' in l or 'BLOCKLIST_FILE' in l]"`
Expected: prints the exact line numbers referencing `config.OUTREACH_DIR` / `config.BLOCKLIST_FILE` — use these to make the edit precise instead of guessing at line numbers that may have shifted.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_suppress.py
import pytest


@pytest.fixture(autouse=True)
def isolated_corpus(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RESUME_CORPUS", raising=False)
    from resume_rag import config

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    config.configure(corpus_root=corpus)
    yield corpus
    config.configure(corpus_root=None)


def test_load_suppress_does_not_reference_outreach_dir():
    from resume_rag import config

    assert not hasattr(config, "OUTREACH_DIR")
    assert not hasattr(config, "BLOCKLIST_FILE")


def test_load_suppress_works_with_no_blocklist_file():
    from resume_rag.suppress import load_suppress

    result = load_suppress()
    assert result.get("count", 0) == 0


def test_load_suppress_reads_local_blocklist(isolated_corpus):
    from resume_rag import config
    from resume_rag.suppress import load_suppress

    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    config.LOCAL_BLOCKLIST_PATH.write_text("blocked@example.com\n", encoding="utf-8")
    result = load_suppress()
    assert result.get("count", 0) >= 1
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_suppress.py -v`
Expected: `test_load_suppress_does_not_reference_outreach_dir` FAILs (config still has `OUTREACH_DIR` — wait, Task 1 already removed it from config.py, so this assertion should already pass; the one that fails here is whichever assertion depends on `suppress.py` itself still importing/reading `config.OUTREACH_DIR`, which now raises `AttributeError` inside `load_suppress()`). Confirm the actual failure is an `AttributeError: module 'resume_rag.config' has no attribute 'OUTREACH_DIR'` raised from inside `suppress.py`.

- [ ] **Step 4: Edit `resume_rag/suppress.py`**

Using the line numbers found in Step 1, remove the block that reads `config.OUTREACH_DIR` / `config.BLOCKLIST_FILE` and merges it into the suppress set, leaving `LOCAL_BLOCKLIST_PATH` as the only local source (it was already being read before that block — this step only deletes the extra origin-specific source, it does not change how `LOCAL_BLOCKLIST_PATH` itself is read).

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_suppress.py -v`
Expected: all tests PASS.

---

### Task 3: `ingest.py` — route through `config.configure()`, rename `--root` to `--corpus`

**Files:**
- Modify: `resume_rag/ingest.py:191-198` (argument parsing block)

**Interfaces:**
- Consumes: `config.configure(corpus_root=...)`, `config.require_corpus_root()` (Task 1)
- Produces: `modern-recruiter ingest --corpus PATH` flag name that Task 6's CLI dispatcher forwards to.

- [ ] **Step 1: Edit the argument parsing block**

Replace:

```python
    parser = argparse.ArgumentParser(description="Ingest resumes (hybrid-ready, incremental)")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--folder", action="append", default=[])
    parser.add_argument("--root", type=Path, default=config.RESUMES_ROOT)
    args = parser.parse_args(argv)

    root = args.root
    folders = discover_role_folders(root)
```

with:

```python
    parser = argparse.ArgumentParser(description="Ingest resumes (hybrid-ready, incremental)")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--folder", action="append", default=[])
    parser.add_argument("--corpus", type=str, default=None, help="Resume corpus folder")
    args = parser.parse_args(argv)

    config.configure(corpus_root=args.corpus)
    root = config.require_corpus_root()
    folders = discover_role_folders(root)
```

- [ ] **Step 2: Verify the help text and a clear failure with no corpus configured**

Run: `python -m resume_rag.ingest --help`
Expected: shows `--corpus CORPUS` in the options list, no `--root`.

Run: `MODERN_RECRUITER_HOME=/tmp/does-not-exist-mr-home python -m resume_rag.ingest` (on a machine/shell with no `RESUME_CORPUS` set and no real `~/.modern-recruiter/config.json`)
Expected: exits with `RuntimeError: no corpus configured — pass --corpus, set RESUME_CORPUS, or run \`modern-recruiter init\`` instead of a `TypeError`/`AttributeError` stack trace from deep inside `discover_role_folders`.

- [ ] **Step 3: Verify a real run against an empty synthetic folder works**

Run (PowerShell): `New-Item -ItemType Directory -Force "$env:TEMP\mr_smoke_corpus" | Out-Null; python -m resume_rag.ingest --corpus "$env:TEMP\mr_smoke_corpus"`
Expected: prints `Root: ...mr_smoke_corpus`, `Role folders (0):`, `Total documents: 0`, and exits 0 (torch/sentence-transformers still load — this is a real embedder init, just with nothing to embed. If model download is undesirable in this environment, note the result and move on; the point of this check is that path resolution and folder discovery no longer crash, not that a GPU is present.)

---

### Task 4: `jobs.py` — explicit corpus handoff to the ingest subprocess

**Files:**
- Modify: `agent_resume/jobs.py:51-95` (`start_ingest`)

**Interfaces:**
- Consumes: `config.require_corpus_root()` (Task 1), `--corpus` flag (Task 3)
- Produces: unchanged `start_ingest(*, reset: bool = False, folder: str | None = None) -> dict[str, Any]` signature — callers in `agent_resume/api.py` are untouched.

**Context:** `start_ingest` currently relies on `cwd=str(config.RESUMES_ROOT)` and a `PYTHONPATH` env hack for the subprocess to find its corpus and its own package. With `RESUMES_ROOT` now explicitly resolved rather than inferred, the subprocess must be told the corpus directly rather than relying on `cwd` alone — pass it via `--corpus` so it works identically regardless of what `cwd` ends up being on whatever OS this runs on.

- [ ] **Step 1: Edit `start_ingest`**

Replace:

```python
    cmd = [sys.executable, "-m", "resume_rag.ingest"]
    if reset:
        cmd.append("--reset")
    if folder:
        cmd.extend(["--folder", folder])

    env_path = str(config.AI_ROOT)
    import os

    env = dict(os.environ)
    existing = env.get("PYTHONPATH") or ""
    if env_path not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (env_path + os.pathsep + existing) if existing else env_path

    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        cwd=str(config.RESUMES_ROOT),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
```

with:

```python
    corpus_root = config.require_corpus_root()
    cmd = [sys.executable, "-m", "resume_rag.ingest", "--corpus", str(corpus_root)]
    if reset:
        cmd.append("--reset")
    if folder:
        cmd.extend(["--folder", folder])

    import os

    env = dict(os.environ)
    env["RESUME_CORPUS"] = str(corpus_root)
    env_path = str(config.AI_ROOT)
    existing = env.get("PYTHONPATH") or ""
    if env_path not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (env_path + os.pathsep + existing) if existing else env_path

    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        cwd=str(corpus_root),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
```

(Both `--corpus` and `RESUME_CORPUS` are set — belt-and-suspenders, since `--corpus` always wins per the priority chain in Task 1, and the env var is a safety net if `cmd` is ever invoked with the flag stripped.)

- [ ] **Step 2: Manual verification**

Run:
```python
python -c "
from resume_rag import config
from agent_resume import jobs
import tempfile, pathlib, time

corpus = pathlib.Path(tempfile.mkdtemp())
config.configure(corpus_root=corpus)
job = jobs.start_ingest()
print(job)
time.sleep(3)
print(jobs.status(job['job_id']))
"
```
Expected: `start_ingest` returns a dict with `state: running` and a real `pid`; `jobs.status(...)` after the sleep shows either `running` (still embedding) or `done`/`failed` — either is fine, the point is no immediate crash from a bad `cwd`/missing corpus, and the log file at the printed `log` path contains `Root: <corpus>` as its first line.

---

### Task 5: Init wizard

**Files:**
- Create: `agent_resume/wizard.py`
- Test: `tests/test_wizard.py`

**Interfaces:**
- Consumes: `user_config.load()/save()` (Task 1), `config.configure()` (Task 1)
- Produces: `wizard.validate_corpus_path(raw: str) -> tuple[bool, str]` (pure — `(ok, message)`), `wizard.detect_hardware() -> dict` (pure, `{"cuda_available": bool, "device_name": str | None, "vram_gb": float | None}`), `wizard.run_interactive(stdin_lines: list[str] | None = None) -> dict` (the orchestration; `stdin_lines` is an injection point for tests so the real prompt loop can be exercised without a live terminal), used by Task 6's `init` subcommand as `from agent_resume.wizard import run_interactive`.

**Context:** Plan 1 wires the wizard for the corpus path and the three providers that already exist in `llm.py` (OpenRouter, Gemini, Ollama Cloud). Plan 2 adds OpenAI/Anthropic/local-Ollama to the same provider menu — this task's provider list is intentionally not the final one.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_wizard.py
import pytest


def test_validate_corpus_path_rejects_missing_dir(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    ok, msg = validate_corpus_path(str(tmp_path / "does_not_exist"))
    assert ok is False
    assert "not exist" in msg.lower()


def test_validate_corpus_path_rejects_file(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    f = tmp_path / "a_file.txt"
    f.write_text("x")
    ok, msg = validate_corpus_path(str(f))
    assert ok is False
    assert "not a folder" in msg.lower() or "directory" in msg.lower()


def test_validate_corpus_path_warns_on_empty_dir_but_accepts(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    d = tmp_path / "empty_corpus"
    d.mkdir()
    ok, msg = validate_corpus_path(str(d))
    assert ok is True
    assert "empty" in msg.lower() or "no documents" in msg.lower()


def test_validate_corpus_path_accepts_dir_with_files(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    d = tmp_path / "corpus"
    d.mkdir()
    (d / "resume.pdf").write_bytes(b"%PDF-1.4 fake")
    ok, msg = validate_corpus_path(str(d))
    assert ok is True


def test_detect_hardware_returns_expected_shape():
    from agent_resume.wizard import detect_hardware

    result = detect_hardware()
    assert "cuda_available" in result
    assert isinstance(result["cuda_available"], bool)


def test_run_interactive_writes_global_config(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    corpus = tmp_path / "resumes"
    corpus.mkdir()

    from agent_resume import wizard

    # Simulated stdin: skip every provider prompt, then give the corpus path,
    # then decline the immediate-ingest offer. Exact prompt order/count is
    # defined by run_interactive's own implementation in Step 3 below.
    answers = ["", "", "", str(corpus), "n"]
    wizard.run_interactive(stdin_lines=answers)

    from resume_rag import user_config

    saved = user_config.load()
    assert saved.get("corpus_path") == str(corpus.resolve())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_wizard.py -v`
Expected: `ModuleNotFoundError: No module named 'agent_resume.wizard'`

- [ ] **Step 3: Create `agent_resume/wizard.py`**

```python
"""First-run setup wizard: hardware detect, provider keys, corpus path.

`modern-recruiter init` runs this explicitly. `chat`/`mcp`/`serve` run it
inline the first time no corpus can be resolved at all (see agent_resume/main.py).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from resume_rag import config, user_config

# (provider_id, env_var_name, human_label) — Plan 2 extends this list with
# openai / anthropic / ollama_local without changing this task's shape.
PROVIDERS: list[tuple[str, str, str]] = [
    ("openrouter", "OPENROUTER_API_KEY", "OpenRouter (many models, free tier available)"),
    ("gemini", "GOOGLE_API_KEY", "Google Gemini"),
    ("ollama_cloud", "OLLAMA_API_KEY", "Ollama Cloud"),
]


def validate_corpus_path(raw: str) -> tuple[bool, str]:
    raw = (raw or "").strip()
    if not raw:
        return False, "No path given."
    path = Path(raw).expanduser()
    if not path.exists():
        return False, f"'{path}' does not exist."
    if not path.is_dir():
        return False, f"'{path}' is not a folder/directory."
    has_files = any(p.is_file() for p in path.rglob("*"))
    if not has_files:
        return True, f"'{path}' exists but is empty — no documents to ingest yet."
    return True, f"'{path}' looks good."


def detect_hardware() -> dict[str, Any]:
    result: dict[str, Any] = {"cuda_available": False, "device_name": None, "vram_gb": None}
    try:
        import torch

        if torch.cuda.is_available():
            result["cuda_available"] = True
            result["device_name"] = torch.cuda.get_device_name(0)
            result["vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 1
            )
    except Exception:
        pass
    return result


class _LineReader:
    """Reads from a fixed list in tests, or real stdin interactively."""

    def __init__(self, lines: list[str] | None):
        self._lines = lines
        self._i = 0

    def ask(self, prompt: str) -> str:
        if self._lines is not None:
            val = self._lines[self._i] if self._i < len(self._lines) else ""
            self._i += 1
            return val
        return input(prompt)


def run_interactive(stdin_lines: list[str] | None = None) -> dict[str, Any]:
    reader = _LineReader(stdin_lines)
    print("=== modern-recruiter setup ===")

    hw = detect_hardware()
    if hw["cuda_available"]:
        print(f"GPU detected: {hw['device_name']} (~{hw['vram_gb']} GB VRAM) — embeddings will use CUDA.")
    else:
        print("No CUDA GPU detected — embeddings will run on CPU (slower, still works).")

    saved = user_config.load()
    provider_order: list[str] = []
    for provider_id, env_var, label in PROVIDERS:
        key = reader.ask(f"API key for {label} (blank to skip): ").strip()
        if key:
            saved[env_var] = key
            provider_order.append(provider_id)

    while True:
        raw_path = reader.ask("Path to your resume corpus folder: ").strip()
        ok, msg = validate_corpus_path(raw_path)
        print(msg)
        if ok:
            break
        if stdin_lines is not None:
            # Non-interactive test mode: don't loop forever on bad fixture input.
            break

    resolved = Path(raw_path).expanduser().resolve()
    saved["corpus_path"] = str(resolved)
    if provider_order:
        saved["provider_order"] = provider_order
    user_config.save(saved)
    config.configure(corpus_root=resolved)

    do_ingest = reader.ask("Run the first ingest now? [y/N]: ").strip().lower()
    if do_ingest == "y":
        from resume_rag import ingest

        ingest.main(["--corpus", str(resolved)])

    print(f"Setup complete. Corpus: {resolved}")
    print(f"Config saved to: {user_config.global_config_path()}")
    return saved


def main(argv: list[str] | None = None) -> int:
    run_interactive()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_wizard.py -v`
Expected: all tests PASS.

---

### Task 6: `modern-recruiter` CLI dispatcher + `pyproject.toml` entry point

**Files:**
- Create: `agent_resume/main.py`
- Modify: `pyproject.toml:27-33` (`[project.scripts]`)
- Test: `tests/test_main_dispatch.py`

**Interfaces:**
- Consumes: `wizard.run_interactive` (Task 5), `config.resolve_corpus_root`/`configure` (Task 1), existing `resume_rag.ingest.main`, `resume_rag.chat.main`, `agent_resume.mcp_server.main`, `agent_resume.http_server.main`, `resume_rag.eval_run.main`, `agent_resume.cli.main`.
- Produces: `main(argv: list[str] | None = None) -> int`, the sole `modern-recruiter` console-script target.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_main_dispatch.py
from unittest.mock import patch


def test_no_subcommand_prints_help_and_exits_nonzero(capsys):
    from agent_resume.main import main

    code = main([])
    assert code != 0
    captured = capsys.readouterr()
    assert "modern-recruiter" in captured.out + captured.err


def test_ingest_subcommand_dispatches_with_ensured_corpus(monkeypatch, tmp_path):
    from agent_resume import main as main_mod

    corpus = tmp_path / "resumes"
    corpus.mkdir()
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RESUME_CORPUS", str(corpus))

    called = {}

    def fake_ingest_main(argv):
        called["argv"] = argv
        return 0

    with patch.object(main_mod, "_ingest_main", fake_ingest_main):
        code = main_mod.main(["ingest", "--reset"])

    assert code == 0
    assert "--reset" in called["argv"]


def test_tools_subcommand_forwards_remaining_argv(monkeypatch, tmp_path):
    from agent_resume import main as main_mod

    corpus = tmp_path / "resumes"
    corpus.mkdir()
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RESUME_CORPUS", str(corpus))

    called = {}

    def fake_cli_main(argv):
        called["argv"] = argv
        return 0

    with patch.object(main_mod, "_tools_main", fake_cli_main):
        code = main_mod.main(["tools", "status"])

    assert code == 0
    assert called["argv"] == ["status"]


def test_chat_triggers_wizard_when_no_corpus_resolvable(monkeypatch, tmp_path):
    from agent_resume import main as main_mod

    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RESUME_CORPUS", raising=False)

    wizard_called = {}

    def fake_wizard():
        wizard_called["ran"] = True
        corpus = tmp_path / "wizard_corpus"
        corpus.mkdir()
        from resume_rag import config

        config.configure(corpus_root=corpus)
        return {"corpus_path": str(corpus)}

    def fake_chat_main(argv):
        return 0

    with patch.object(main_mod, "_run_wizard", fake_wizard), \
         patch.object(main_mod, "_chat_main", fake_chat_main):
        code = main_mod.main(["chat"])

    assert code == 0
    assert wizard_called.get("ran") is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main_dispatch.py -v`
Expected: `ModuleNotFoundError: No module named 'agent_resume.main'`

- [ ] **Step 3: Create `agent_resume/main.py`**

```python
"""`modern-recruiter` — single CLI entry point, dispatches to subcommands."""

from __future__ import annotations

import argparse
import sys

from resume_rag import config


def _ingest_main(argv: list[str]) -> int:
    from resume_rag.ingest import main as real_main

    return real_main(argv)


def _chat_main(argv: list[str]) -> int:
    from resume_rag.chat import main as real_main

    return real_main(argv)


def _mcp_main(argv: list[str]) -> int:
    from agent_resume.mcp_server import main as real_main

    real_main()
    return 0


def _serve_main(argv: list[str]) -> int:
    from agent_resume.http_server import main as real_main

    return real_main(argv) if _accepts_argv(real_main) else real_main()


def _eval_main(argv: list[str]) -> int:
    from resume_rag.eval_run import main as real_main

    return real_main(argv) if _accepts_argv(real_main) else real_main()


def _tools_main(argv: list[str]) -> int:
    from agent_resume.cli import main as real_main

    return real_main(argv)


def _run_wizard() -> dict:
    from agent_resume.wizard import run_interactive

    return run_interactive()


def _accepts_argv(fn) -> bool:
    import inspect

    try:
        return len(inspect.signature(fn).parameters) > 0
    except (TypeError, ValueError):
        return False


def _ensure_corpus(cli_corpus: str | None) -> None:
    """Resolve the corpus for commands that need one; run the wizard inline if nothing resolves."""
    resolved = config.configure(corpus_root=cli_corpus)
    if resolved is None:
        _run_wizard()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv

    parser = argparse.ArgumentParser(prog="modern-recruiter", description="Local-first resume RAG")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("init", help="First-run setup wizard")

    p = sub.add_parser("ingest", help="Index new/changed resumes")
    p.add_argument("--corpus", default=None)
    p.add_argument("--reset", action="store_true")
    p.add_argument("--folder", action="append", default=[])

    p = sub.add_parser("chat", help="Interactive chat over the corpus")
    p.add_argument("--corpus", default=None)
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("mcp", help="Run the MCP stdio server")
    p.add_argument("--corpus", default=None)

    p = sub.add_parser("serve", help="Run the loopback HTTP server")
    p.add_argument("--corpus", default=None)

    p = sub.add_parser("eval", help="Run the eval suite")
    p.add_argument("--corpus", default=None)

    p = sub.add_parser("tools", help="JSON CLI passthrough (see `tools --help`)")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    args, _unknown = parser.parse_known_args(argv)

    if args.cmd is None:
        parser.print_help()
        return 2

    if args.cmd == "init":
        _run_wizard()
        return 0

    if args.cmd == "tools":
        _ensure_corpus(None)
        return _tools_main(args.rest)

    _ensure_corpus(getattr(args, "corpus", None))

    if args.cmd == "ingest":
        forward = ["--corpus", str(config.require_corpus_root())]
        if args.reset:
            forward.append("--reset")
        for f in args.folder:
            forward.extend(["--folder", f])
        return _ingest_main(forward)

    if args.cmd == "chat":
        return _chat_main(args.rest)

    if args.cmd == "mcp":
        return _mcp_main([])

    if args.cmd == "serve":
        return _serve_main([])

    if args.cmd == "eval":
        return _eval_main([])

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_main_dispatch.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Update `pyproject.toml` scripts**

Replace:

```toml
[project.scripts]
resume-chat = "resume_rag.chat:main"
resume-ingest = "resume_rag.ingest:main"
resume-eval = "resume_rag.eval_run:main"
resume-agent = "agent_resume.cli:main"
resume-mcp = "agent_resume.mcp_server:main"
resume-http = "agent_resume.http_server:main"
```

with:

```toml
[project.scripts]
modern-recruiter = "agent_resume.main:main"
```

- [ ] **Step 6: Full local verification**

Run: `pip install -e . && modern-recruiter --help`
Expected: help text lists `init`, `ingest`, `chat`, `mcp`, `serve`, `eval`, `tools` as subcommands, exit code 0.

Run: `pytest tests/ -v`
Expected: every test written across Tasks 1-6 PASSes.

- [ ] **Step 7: Mark task complete**

No git commit — this repo has no `.git` yet (Global Constraints). Check every box above, confirm the full `pytest tests/ -v` run in Step 6 is green, and move to Plan 2.
