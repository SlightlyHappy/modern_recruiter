# Modern Recruiter — Open Source Release Design

Written 2026-08-04. Companion to `HANDOFF.txt` (phases 2-7); this spec locks
the concrete decisions HANDOFF left open and adds an enterprise-grade tier
on top of the baseline public-OSS release.

## Goal

Ship `modern-recruiter`: a local-first resume RAG tool + MCP server, installable
via `pip`/`pipx`, that a stranger can clone, configure, and start chatting with
in under 10 commands — with no candidate data, no secrets, and no company
branding anywhere in the tree, at a rigor level that reads as institutionally
trustworthy (not just a clean personal project).

Target pipeline (user-confirmed):
`git clone` → `pip install -e .` → `modern-recruiter init` (API key + corpus
path, first-run wizard) → `modern-recruiter ingest` → `modern-recruiter chat`.
Same corpus + index also serve `modern-recruiter mcp` for Claude Desktop/Code.

## Identity decisions (locked)

- Distribution / console command name: `modern-recruiter`
- GitHub: `github.com/slightlyhappy/modern-recruiter`
- License: Apache-2.0. Copyright line: `Copyright 2026 the Modern Recruiter
  contributors` (no personal name attached).
- PyPI publish: deferred. `release.yml` is written correctly but its publish
  step stays inert until the trusted-publisher (OIDC) is registered on PyPI
  by the repo owner.
- Module names `resume_rag` and `agent_resume` are kept (HANDOFF: descriptive,
  neutral, renaming buys churn with no benefit).

## 1. Corpus & config resolution (Phase 2 — critical path)

Replace `resume_rag/config.py:12`'s `RESUMES_ROOT = AI_ROOT.parent` with
explicit resolution, priority order:

1. `--corpus` CLI flag
2. `RESUME_CORPUS` environment variable
3. `~/.modern-recruiter/config.json` (`"corpus_path"` key)
4. Interactive prompt — auto-triggered the first time any command needs a
   corpus and none of the above resolve (not gated behind explicitly running
   `init`)

Derived paths, re-homed:

- `RAG_HOME` → `<corpus>/.modern-recruiter/` (index, chroma, manifest,
  decisions.jsonl, notes.jsonl, mandates.json, local_blocklist.txt, jobs/,
  exports/ — all inside the corpus folder, all gitignored, all removable by
  deleting one folder)
- `EXPORT_DIR` → `<RAG_HOME>/exports/` (was `AI_exports` sibling of origin
  corpus)
- `OUTREACH_DIR` / `BLOCKLIST_FILE` → **deleted**. `config.py` already defines
  `LOCAL_BLOCKLIST_PATH`; `suppress.py` stops reading the second,
  origin-specific outreach-campaign source and uses only the plain local file.
- `SKIP_DIRS` shrinks from origin-layout-specific names (`AI`, `AI_exports`,
  `ApplicantOutreachCampaign`, `brand`, `proposals`, `data`, `docs`) to generic
  noise only: `.git`, `.modern-recruiter`, `__pycache__`, `.venv`, `venv`,
  `node_modules`, and anything starting with `.`. Additional excludes are
  user-configurable via `"exclude_dirs"` in `config.json`.

Two different files are both named `.modern-recruiter` but never overlap in
content or location, and this gets called out explicitly in the README to
avoid it reading as a bug:

- `~/.modern-recruiter/config.json` — global, holds provider keys + last-used
  corpus path. Never contains candidate data.
- `<corpus>/.modern-recruiter/` — per-corpus, holds the index + memory. Never
  contains API keys.

**Acceptance test**: install into a clean venv in a temp directory, point at
an arbitrary folder anywhere on disk, ingest successfully. (Matches HANDOFF's
stated gate for this phase.)

## 2. Unified CLI + first-run wizard (Phase 4 + CLI consolidation)

New dispatcher module `agent_resume/main.py`, one console script
(`modern-recruiter = agent_resume.main:main`), replacing the six existing
scripts (`resume-chat`, `resume-ingest`, `resume-eval`, `resume-agent`,
`resume-mcp`, `resume-http`) outright — pre-1.0, no back-compat owed.

```
modern-recruiter init      # wizard
modern-recruiter ingest    # wraps resume_rag.ingest.main
modern-recruiter chat      # wraps resume_rag.chat.main
modern-recruiter mcp       # wraps agent_resume.mcp_server.main
modern-recruiter serve     # wraps agent_resume.http_server.main
modern-recruiter eval      # wraps resume_rag.eval_run.main
modern-recruiter tools ... # forwards argv to agent_resume.cli.main
```

`python -m resume_rag.chat` / `python -m resume_rag.ingest` etc. keep working
unchanged as a documented power-user fallback — module entry points are not
touched.

### `init` wizard behavior

1. Detect hardware: CUDA available? VRAM? → pick `EMBED_DEVICE` default
   (`auto` already exists in config.py and stays the runtime default; the
   wizard's detection is just to print an informative summary and let the
   user override).
2. Ask which LLM provider(s) to configure (multi-select, order = failover
   priority, primary first). For each: collect key (or local server URL for
   `ollama_local`), validate with one cheap live call, report failure clearly
   instead of deferring to first chat message.
3. Ask for corpus path. Validate it exists and contains at least one
   document (by extension or magic-byte sniff, see Phase 3).
4. Write `~/.modern-recruiter/config.json` with `0600` permissions.
5. Offer to run `ingest` immediately.

If `chat` / `mcp` / `serve` is invoked with no corpus resolvable at all, the
same wizard fires inline instead of erroring.

## 3. Provider architecture

`llm.py`'s three hardcoded functions (`chat_openrouter`, `chat_gemini`,
`chat_ollama_cloud`) generalize into a small provider registry:

```python
PROVIDERS: dict[str, ProviderSpec]  # chat_fn, stream_fn, validate_fn, default_models, requires_key
```

New providers added:

- `openai` — Chat Completions API. Default model via `RESUME_OPENAI_MODEL`
  env override (following the existing `RESUME_EMBED_MODEL` pattern), sane
  built-in default.
- `anthropic` — Messages API. Default model via `RESUME_ANTHROPIC_MODEL`.
- `ollama_local` — localhost Ollama, **no API key** (`RESUME_OLLAMA_LOCAL_BASE`,
  default `http://localhost:11434`). This is the provider that makes "even
  chat can be fully local" literally true, not just a claim.

Failover order (`_candidate_chain()`) becomes driven by `provider_order` in
`config.json` (set by the wizard, primary first). Default when unset:
`openrouter → gemini → ollama_cloud → openai → anthropic → ollama_local`
(free/cheap tried first, matching current behavior, with paid providers
appended rather than reordering what already works).

Streaming variants added for `openai` and `anthropic` (both SSE); `ollama_local`
reuses the existing `ollama_cloud` streaming shape minus the auth header.

## 4. Ingest hardening (Phase 3)

- `collect_docs()`: recursive glob (`rglob`), respecting `SKIP_DIRS`. Adds
  `.docx` support via `python-docx` (new **base** dependency — small,
  pure-Python, and ~13% of real corpora are Word documents per HANDOFF's own
  measurement, so this isn't optional-extra territory).
- `sniff_kind(path) -> "pdf" | "docx" | "doc" | "txt" | "unknown"`: reads the
  first bytes of every file and routes on content (`%PDF`, `PK\x03\x04` →
  docx/zip, OLE header `D0 CF 11 E0` → legacy `.doc`), never trusting the
  extension — directly addresses the 520-mislabeled-file problem HANDOFF
  measured on the real corpus.
- Legacy `.doc`: no maintained pure-Python parser exists. Best-effort salvage:
  scan the OLE byte stream for runs of printable text. Documented as
  best-effort, not a promise of clean extraction — matches HANDOFF's own
  phrasing.
- Flat-folder support: a corpus root containing resumes directly (no role
  subfolders) is treated as one implicit role folder (`"General"`) rather
  than yielding zero results with no error.
- Image-only PDFs: already tracked via the `empty` counter in the ingest
  report; the printed summary becomes explicit — *"N files had no extractable
  text (possibly scanned images) — see last_ingest_report.json"* — instead of
  a bare number.
- **Flagged, not fixed**: `extract_emails_phones()`'s phone regex hardcodes an
  India-specific heuristic (bare 10-digit numbers starting `6789` → assume
  `+91`). Left as-is for v0.1 with an explicit README callout under
  Configuration/Known Limitations. A correct global fix means adopting the
  `phonenumbers` library and doing region inference — real scope, kept out of
  this pass by default. (Say the word and it goes in instead.)

## 5. De-branding + taxonomy externalization (Phase 5)

All 12 origin-company string sites replaced with generic text (10 listed in
HANDOFF + 2 more found in `agent_resume/http_server.py:89,148` during this
pass — `grep -riE "bear" .` is the verification command, expect zero hits
after this phase).

`taxonomy.py`'s `ROLE_ALIASES` / `SKILL_PATTERNS` (currently hardcoded
UAV/aerospace/defence) move to `resume_rag/taxonomy/default.json` — **JSON,
not YAML**, to avoid adding a new dependency, consistent with the existing
`manifest.json`/`config.json`/`persons.json` pattern already in the codebase.
Default pack is genuinely generic (engineering, sales, operations, product,
finance, HR, general leadership). The existing UAV/defence pack is not
deleted — it's real, useful work — it's repackaged as
`examples/taxonomy_packs/aerospace_defence.json`, demonstrating the
extensibility point instead of being thrown away. Loaded via
`RESUME_TAXONOMY_PATH` env var or `"taxonomy_path"` in `config.json`.

`recruiter.py`'s `SYSTEM_BASE` persona prompt: `"Bear Systems' internal
recruiter"` → `"an internal recruiter"` (generic). Full pluggable-persona
support is out of scope for v0.1 — one good generic default only.

## 6. Synthetic corpus + tests (Phase 6)

`samples/` — 8-12 fabricated resumes spanning the new generic default
taxonomy, mixed formats (some PDF, some DOCX, some TXT, one image-only PDF to
exercise the OCR-gap detection), invented names, `@example.com` addresses,
`555-01xx` phone numbers, varied enough to let retrieval tests discriminate
between candidates. `samples/README.md` states plainly these are synthetic.
Generation is a one-off dev script (uses `reportlab`/`Pillow` as dev-only
dependencies, not runtime deps).

`resume_rag/eval_set.json` regenerated against `samples/` with the same
schema (`id`, `type: contact|search`, `query`, `expectations`) — the original
was excluded from the copy because it referenced real people.

pytest suite:

- **unit**: identity resolution (`identity.py`), chunking (`extract.py
  chunk_text`), magic-byte sniffing (`sniff_kind`), and — highest priority —
  **config resolution priority order**, since that's the Phase 2 critical-path
  fix and the thing most likely to silently regress.
- **smoke**: ingest `samples/` → search → assert expected candidates rank
  top-k per `eval_set.json`.
- CI runs CPU-only; `EMBED_DEVICE=auto` must be verified to fall back to CPU
  cleanly on a GPU-less runner (no CUDA-only code paths).

## 7. Packaging (Phase 7)

- `LICENSE`: full Apache-2.0 text. SPDX identifier in `pyproject.toml`.
- `pyproject.toml`: renamed to `modern-recruiter`, single console script,
  rewritten description, `readme`/`license`/`keywords`/`urls` (Homepage,
  Issues → `github.com/slightlyhappy/modern-recruiter`), classifiers (Python
  3.10-3.12, License :: OSI Approved :: Apache Software License, Development
  Status :: 3 - Alpha), pinned/bounded deps for `torch` and `chromadb`
  specifically (both break APIs between minor versions per HANDOFF's own
  note), `[tool.ruff]` / `[tool.pytest.ini_options]` / `[tool.mypy]`
  configured here rather than separate files.
- `README.md`: one-sentence value prop above the fold, privacy pitch
  ("candidate resumes never leave your machine"), quickstart (install → init
  → ingest → chat, under 10 lines), copy-pasteable MCP JSON block for Claude
  Desktop/Code, hardware expectations (CPU vs CUDA timings), configuration
  reference, Known Limitations (phone-parsing region bias, legacy `.doc`
  best-effort), Contributing/License footer.
- `.gitignore`: `.env`, `*.sqlite`, `.modern-recruiter/`, `corpus/`,
  `__pycache__/`, `.venv/`, `dist/`, `build/`, `*.egg-info/`, common resume
  extensions at repo root as a belt-and-suspenders guard against accidental
  candidate-data commits.
- `SECURITY.md`: private vulnerability reporting instructions; explicit note
  that the tool handles PII locally and users are responsible for their own
  candidates' lawful data handling.
- `CONTRIBUTING.md`: dev setup, running tests, style, PR expectations. Short.
- `CODE_OF_CONDUCT.md`: Contributor Covenant, standard text.
- `.github/workflows/ci.yml`: lint (ruff) + type-check (mypy) + tests, matrix
  3.10/3.11/3.12 × ubuntu/windows.
- `.github/workflows/release.yml`: tag → build → publish-to-PyPI job present
  but gated inert (no working OIDC trust relationship configured yet) until
  the repo owner sets up the PyPI trusted publisher.
- `.github/ISSUE_TEMPLATE/` (bug report, feature request),
  `PULL_REQUEST_TEMPLATE.md`, `dependabot.yml` (weekly).
- `CHANGELOG.md` (Keep a Changelog format), version starts at `0.1.0`.

## 8. Enterprise tier (user-confirmed, added on top of the above)

- **SAST**: CodeQL workflow (`.github/workflows/codeql.yml`) scanning Python
  on push/PR + weekly schedule.
- **Dependency vulnerability scanning**: `pip-audit` run in CI on every PR
  (catches known CVEs in resolved dependencies; Dependabot alone only bumps
  versions, it doesn't gate a PR on a live CVE match).
- **Type checking**: mypy added to `ci.yml` as a required job. Given the
  codebase currently has zero type-checking gate, this pass adds type hints
  where missing and a `mypy.ini`/`[tool.mypy]` config permissive enough
  (`--ignore-missing-imports` for untyped third-party libs like `chromadb`)
  not to be a wall of unrelated noise, tightened over time.
- **Pre-commit hooks**: `.pre-commit-config.yaml` running ruff + mypy locally
  before commit, mirroring the CI gates.
- **Coverage gate**: `pytest --cov` with a minimum threshold enforced in CI
  (starting threshold set to whatever the new Phase 6 test suite actually
  achieves, not an arbitrary aspirational number — a coverage gate that's
  already failing on day one is worse than no gate).
- **Governance**: lightweight `MAINTAINERS.md` and `CODEOWNERS` (routes all
  PRs to the repo owner for now — trivial for a single-maintainer project,
  but the file existing signals a real review process rather than
  merge-on-green).
- **Threat model**: `docs/THREAT_MODEL.md` — what data the tool touches
  (resume text/PII, never leaves the machine except explicit chat-completion
  calls to the user's chosen provider), trust boundaries (a compromised LLM
  provider account/API key sees prompt content including resume excerpts; a
  compromised host machine sees everything), and what's explicitly out of
  scope (the tool doesn't defend against a compromised local machine).
- **Signed release artifacts**: `release.yml` generates a `SHA256SUMS` file
  for build artifacts and the workflow itself runs under GitHub's OIDC
  identity so the release provenance is attestable (SLSA-lite) even before
  full PyPI trusted publishing is switched on.

## Explicit non-goals for this pass

- OCR for image-only PDFs (detect-and-report only, per HANDOFF)
- A web UI, ATS integrations, multi-user support (per HANDOFF's "do not
  over-scope v1")
- Pluggable/multiple recruiter personas (one good generic default only)
- Global phone-number parsing correctness (flagged, not fixed, see Phase 3)
- Actually cutting a PyPI release / registering the trusted publisher
  (mechanically ready, execution deferred to the repo owner)

## Verification gate (unchanged from HANDOFF, still authoritative)

All of HANDOFF.txt's 7 pre-publish checks still apply before `git init` and
before any push — no personal data, no secrets, no dev-machine paths, no
stray large/binary files, clean install from a different directory, tests
pass against the synthetic corpus only, and a single clean commit history
after `git init`. This spec does not relax that gate; the enterprise-tier
CI additions (CodeQL, pip-audit) only run *after* `git init` happens, since
there is currently no git repository here at all (deliberate, per HANDOFF
hard rule 3) — this design doc itself is saved to disk only, not committed.
