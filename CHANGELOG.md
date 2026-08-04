# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/); versioning follows
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-08-04

Initial public release.

### Added
- Local-first hybrid resume RAG (dense + BM25 + cross-encoder rerank).
- `modern-recruiter` CLI: `init`, `ingest`, `chat`, `mcp`, `serve`, `eval`, `tools`.
- First-run setup wizard: hardware detection, multi-provider chat config, corpus path.
- Chat providers: OpenRouter, Google Gemini, Ollama Cloud, OpenAI, Anthropic, local Ollama.
- MCP stdio server and loopback HTTP server, both wrapping the same tool API.
- DOCX and legacy `.doc` ingest support, magic-byte file-type detection, flat-folder corpora.
- Externalized, swappable domain packs (role taxonomy + scorecards) — generic default,
  example UAV/aerospace/defence pack included.
- Synthetic sample corpus and eval set for trying the tool with no real resumes.
- Persistent decision memory (verdicts, notes) across sessions.
