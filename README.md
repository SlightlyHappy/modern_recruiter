# Modern Recruiter

Local-first resume RAG for recruiters — chat with your candidate corpus
without candidate data ever leaving your machine.

## Why this exists

Nearly every resume-screening tool uploads candidate PII to a vendor. This
one structurally cannot: resumes are embedded on your own hardware (CUDA if
you have it, CPU if you don't), and stay in a local index next to your
resume folder. The only thing that ever leaves your machine is a chat
completion request to whichever LLM provider you choose — and even that is
optional if you run a fully local Ollama model.

Second differentiator: it ships an MCP server, so Claude Desktop, Claude
Code, or any MCP-compatible host gets an agent that can search your private
candidate corpus directly.

## Quickstart

```bash
git clone https://github.com/slightlyhappy/modern-recruiter.git
cd modern-recruiter
pip install -e ".[mcp,cli]"
modern-recruiter init      # pick a provider, paste an API key, point at your resumes
modern-recruiter ingest    # embeds locally — CUDA if available, else CPU
modern-recruiter chat      # start asking about candidates
```

No resumes handy yet? Try it against the bundled synthetic sample corpus first:

```bash
modern-recruiter ingest --corpus samples/
modern-recruiter chat --corpus samples/
```

## MCP setup (Claude Desktop / Claude Code)

Add to your MCP host's config:

```json
{
  "mcpServers": {
    "modern-recruiter": {
      "command": "modern-recruiter",
      "args": ["mcp"]
    }
  }
}
```

Once connected, ask your agent things like *"shortlist candidates for a
senior backend role"* or *"what's Jordan's background in operations?"* —
every claim it makes is grounded in cited resume text, never invented.

## Hardware expectations

- **Embeddings**: run locally, always. CUDA is used automatically if
  available (`bge-base-en-v1.5`, ~440MB, comfortable on an 8GB GPU); CPU
  works too, just slower on large corpora.
- **Reranking**: a cross-encoder (`bge-reranker-base`), same local/CPU story,
  lazy-loaded on first search.
- **Chat**: remote by default (OpenRouter, Gemini, OpenAI, Anthropic, or
  Ollama Cloud — your choice, configured at `init`), or fully local via a
  local Ollama server if you want zero network calls at all.

## Configuration reference

Corpus location is resolved in this order: `--corpus` flag > `RESUME_CORPUS`
environment variable > `~/.modern-recruiter/config.json` > interactive
prompt. Provider keys live only in `~/.modern-recruiter/config.json` (never
in the repo, never in the corpus folder). The index itself lives inside your
corpus folder at `<corpus>/.modern-recruiter/` — delete that folder to wipe
the index without touching your resumes.

Useful environment variable overrides: `RESUME_EMBED_MODEL`,
`RESUME_EMBED_DEVICE` (`auto`/`cuda`/`cpu`), `RESUME_TAXONOMY_PATH` (point at
a different domain pack — see `examples/domain_packs/` for a worked example
built from a real UAV/aerospace/defence recruiting taxonomy).

## Known limitations

- Phone-number extraction assumes Indian mobile numbering (`+91`) for bare
  10-digit numbers. Correct for the corpus this was built against; not yet
  region-aware for other countries. Patches welcome.
- Legacy binary `.doc` files are parsed with best-effort text salvage, not a
  real OLE parser — expect noisier extraction than PDF/DOCX/TXT.
- Scanned, image-only PDFs are detected and reported, not OCR'd. Ingest tells
  you how many files had no extractable text; it doesn't read the pixels.

## Contributing

See `CONTRIBUTING.md`. Bug reports and PRs welcome — this is a young project
(`0.1.0`, API may still move).

## License

Apache-2.0 — see `LICENSE`.
