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

# Plan 2 providers (constants live here so config is the single source of truth)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or ""
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
OPENAI_CHAT_MODEL = os.environ.get("RESUME_OPENAI_MODEL", "gpt-4o-mini")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY") or ""
ANTHROPIC_API_BASE = os.environ.get("ANTHROPIC_API_BASE", "https://api.anthropic.com").rstrip("/")
ANTHROPIC_CHAT_MODEL = os.environ.get("RESUME_ANTHROPIC_MODEL", "claude-haiku-4-5")

OLLAMA_LOCAL_BASE = os.environ.get("RESUME_OLLAMA_LOCAL_BASE", "http://localhost:11434").rstrip("/")
OLLAMA_LOCAL_CHAT_MODEL = os.environ.get("RESUME_OLLAMA_LOCAL_MODEL", "llama3.1")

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


def _refresh_api_keys_from_env() -> None:
    """Re-read provider keys from the process env after dotenv load."""
    global OPENROUTER_API_KEY, GOOGLE_API_KEY, OLLAMA_API_KEY
    global OPENAI_API_KEY, ANTHROPIC_API_KEY

    OPENROUTER_API_KEY = (
        os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY") or ""
    )
    GOOGLE_API_KEY = (
        os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_AI_API_KEY")
        or ""
    )
    OLLAMA_API_KEY = (
        os.environ.get("OLLAMA_API_KEY") or os.environ.get("OLLAMA_CLOUD_API_KEY") or ""
    )
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or ""
    ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY") or ""


def apply_saved_provider_keys() -> None:
    """Load keys from global user config into process env (without overriding existing)."""
    saved = user_config.load()
    for key in (
        "OPENROUTER_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        val = (saved.get(key) or "").strip()
        if val and key not in os.environ:
            os.environ[key] = val
    _refresh_api_keys_from_env()


def configure(corpus_root: str | Path | None = None) -> Path | None:
    """(Re)resolve the corpus root and every path derived from it. Safe to call repeatedly."""
    global RESUMES_ROOT, RAG_HOME, CHROMA_DIR, MANIFEST_PATH, CONTACTS_PATH, PERSONS_PATH
    global BM25_PATH, SUPPRESS_PATH, LAST_INGEST_REPORT, DECISIONS_PATH, NOTES_PATH
    global MANDATES_PATH, LOCAL_BLOCKLIST_PATH, JOBS_DIR, EXPORT_DIR, MODEL_LIST_CACHE
    global LAST_GOOD_MODEL_PATH, EMBED_CACHE_PATH, LEGACY_EMBED_CACHE_PATHS

    resolved = Path(corpus_root).expanduser().resolve() if corpus_root else resolve_corpus_root()
    RESUMES_ROOT = resolved
    _load_env_files(resolved)
    apply_saved_provider_keys()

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
# dispatcher calls configure(corpus_root=...) again once it has parsed --corpus.
configure()
