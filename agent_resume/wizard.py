"""First-run setup wizard: hardware detect, provider keys, corpus path.

`modern-recruiter init` runs this explicitly. `chat`/`mcp`/`serve` run it
inline the first time no corpus can be resolved at all (see agent_resume/main.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from resume_rag import config, user_config

# (provider_id, env_var_name, human_label)
PROVIDERS: list[tuple[str, str, str]] = [
    ("openrouter", "OPENROUTER_API_KEY", "OpenRouter (many models, free tier available)"),
    ("gemini", "GOOGLE_API_KEY", "Google Gemini"),
    ("ollama_cloud", "OLLAMA_API_KEY", "Ollama Cloud"),
    ("openai", "OPENAI_API_KEY", "OpenAI"),
    ("anthropic", "ANTHROPIC_API_KEY", "Anthropic (Claude)"),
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
        print(
            f"GPU detected: {hw['device_name']} (~{hw['vram_gb']} GB VRAM) — "
            "embeddings will use CUDA."
        )
    else:
        print("No CUDA GPU detected — embeddings will run on CPU (slower, still works).")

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

    raw_path = ""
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
