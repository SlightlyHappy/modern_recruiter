# Packaging, README, CI & Enterprise Tier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the now-functional, de-branded, tested codebase into a repo a stranger trusts enough to install — license, README, CI, security scanning, governance docs, coverage gate, type checking — and perform the one-time `git init` + verification gate + first commit, since this repo has had no `.git` at all until this plan's final task.

**Architecture:** Standard OSS packaging layer (LICENSE, README, community docs) plus an enterprise tier on top (CodeQL SAST, `pip-audit` dependency scanning, mypy gate, pre-commit hooks, coverage threshold, `MAINTAINERS.md`/`CODEOWNERS`, a threat model doc, and SHA256SUMS on release artifacts). This plan touches no application logic — everything here is metadata, docs, and CI config, applied against the codebase Plans 1-3 already made correct and tested.

**Tech Stack:** GitHub Actions, `ruff`, `mypy`, `pytest-cov`, `pip-audit`, `pre-commit`.

## Global Constraints

- **This is the ONLY plan that touches git.** Plans 1-3 ran with no `.git` directory at all, deliberately (HANDOFF.txt hard rule 3). This plan's final task runs the full HANDOFF.txt verification gate, and only after every check passes does it run `git init` and create exactly one commit. Every other task in this plan still makes no git calls — file edits only, verified the same way as Plans 1-3 (direct commands, pytest).
- **Never commit real candidate data, secrets, or dev-machine paths.** The verification gate in the final task exists specifically to catch this before the one commit happens.
- Requires Plans 1-3 complete: `modern-recruiter` CLI, provider registry, hardened ingest, de-branded strings, `samples/` synthetic corpus, and the full `tests/` suite all exist and pass.
- Distribution name `modern-recruiter`, GitHub `slightlyhappy/modern-recruiter`, license Apache-2.0, copyright line `Copyright 2026 the Modern Recruiter contributors`.
- Python >=3.10, target 3.10/3.11/3.12, CI matrix ubuntu + windows.
- PyPI publish stays deferred: `release.yml` is written correctly but its publish step does not run automatically — see Task 6.

---

### Task 1: LICENSE + `pyproject.toml` full metadata rewrite

**Files:**
- Create: `LICENSE`
- Modify: `pyproject.toml`

**Interfaces:** None — packaging metadata only.

- [ ] **Step 1: Create `LICENSE`**

Write the full standard Apache License 2.0 text to `LICENSE`, with the appendix copyright notice filled in as:

```
   Copyright 2026 the Modern Recruiter contributors

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

(Use the complete, unmodified Apache-2.0 license text above this notice — it is a standard, well-known document; copy it verbatim from the official `https://www.apache.org/licenses/LICENSE-2.0.txt` source rather than paraphrasing any part of it, since license text must be exact.)

- [ ] **Step 2: Rewrite `pyproject.toml`**

Replace the entire file with (this preserves every addition from Plans 1-3 — the single `modern-recruiter` script, `python-docx` dependency, `mcp`/`cli`/`dev` extras, `domain_packs/*.json` package data, and the `smoke` pytest marker — while adding the new metadata and tool config):

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "modern-recruiter"
version = "0.1.0"
description = "Local-first resume RAG for recruiters: your candidate data never leaves your machine"
readme = "README.md"
license = "Apache-2.0"
requires-python = ">=3.10"
keywords = ["recruiting", "rag", "resume", "mcp", "local-first", "hiring"]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: End Users/Desktop",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Topic :: Office/Business",
    "Topic :: Text Processing :: Indexing",
]
dependencies = [
    "chromadb>=0.5,<2",
    "sentence-transformers>=3,<6",
    "torch>=2.2,<3",
    "rank_bm25>=0.2,<1",
    "requests>=2.31,<3",
    "pymupdf>=1.24,<2",
    "pypdf>=4,<6",
    "python-dotenv>=1,<2",
    "python-docx>=1,<2",
]

[project.urls]
Homepage = "https://github.com/slightlyhappy/modern-recruiter"
Issues = "https://github.com/slightlyhappy/modern-recruiter/issues"
Changelog = "https://github.com/slightlyhappy/modern-recruiter/blob/main/CHANGELOG.md"

[project.optional-dependencies]
mcp = ["mcp>=2.0"]
cli = ["rich", "prompt_toolkit"]
dev = [
    "pytest>=8,<9",
    "pytest-cov>=5,<6",
    "reportlab>=4,<5",
    "Pillow>=10,<12",
    "ruff>=0.6,<1",
    "mypy>=1.11,<2",
    "pip-audit>=2.7,<3",
    "pre-commit>=3.7,<4",
]

[project.scripts]
modern-recruiter = "agent_resume.main:main"

[tool.setuptools]
packages = ["resume_rag", "agent_resume"]

[tool.setuptools.package-data]
resume_rag = ["eval_set.json", "domain_packs/*.json"]

[tool.pytest.ini_options]
markers = [
    "smoke: end-to-end tests that load the real embedding model (slower, CPU-only in CI)",
]
addopts = "--cov=resume_rag --cov=agent_resume --cov-report=term-missing"

[tool.ruff]
target-version = "py310"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP"]

[tool.mypy]
python_version = "3.10"
ignore_missing_imports = true
warn_unused_ignores = true
check_untyped_defs = true
exclude = ["^tests/", "^scripts/", "^samples/"]
```

- [ ] **Step 3: Verify the package still builds and installs**

Run: `pip install -e ".[dev,mcp,cli]"`
Expected: succeeds with no dependency resolution errors (the new version bounds must not conflict with what's already installed from Plans 1-3's work).

Run: `python -c "import resume_rag, agent_resume; print('ok')"`
Expected: prints `ok`.

Run: `modern-recruiter --help`
Expected: unchanged help output from Plan 1 Task 6.

---

### Task 2: Top-level `README.md`

**Files:**
- Create: `README.md`

**Interfaces:** None — documentation only.

- [ ] **Step 1: Write `README.md`**

```markdown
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
```

- [ ] **Step 2: Verify links resolve to real files**

Run: `python -c "
import pathlib
for f in ['LICENSE', 'CONTRIBUTING.md', 'CHANGELOG.md', 'samples/README.md', 'examples/domain_packs/aerospace_defence.json']:
    p = pathlib.Path(f)
    print(f, 'EXISTS' if p.is_file() else 'MISSING')
"`
Expected: `LICENSE` and `samples/README.md` and `examples/domain_packs/aerospace_defence.json` already `EXISTS` (from Task 1 and Plan 3); `CONTRIBUTING.md` and `CHANGELOG.md` show `MISSING` until Task 3 below creates them — that's expected at this point in the plan, not a failure.

---

### Task 3: Community and governance docs

**Files:**
- Create: `.gitignore`
- Create: `SECURITY.md`
- Create: `CONTRIBUTING.md`
- Create: `CODE_OF_CONDUCT.md`
- Create: `MAINTAINERS.md`
- Create: `CODEOWNERS` (in `.github/`)
- Create: `CHANGELOG.md`

**Interfaces:** None — documentation and repo config only.

- [ ] **Step 1: `.gitignore`**

```gitignore
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.venv/
venv/

.env
*.sqlite
*.sqlite3

.modern-recruiter/
corpus/

# Belt-and-suspenders: resume file extensions should never be at repo root
/*.pdf
/*.docx
/*.doc

.coverage
htmlcov/
.mypy_cache/
.ruff_cache/
.pytest_cache/
```

- [ ] **Step 2: `SECURITY.md`**

```markdown
# Security Policy

## Reporting a vulnerability

Please report security issues privately via GitHub's "Report a vulnerability"
button under this repo's Security tab, rather than opening a public issue.
You'll get an acknowledgment within a few days.

## Scope and data handling

Modern Recruiter processes candidate resumes — names, emails, phone numbers,
employment history — entirely on the machine it runs on. It does not upload
resume content anywhere except in the text of chat-completion requests to
whichever LLM provider you explicitly configure.

Users of this tool are responsible for the lawful handling of any candidate
data they process with it, in whatever jurisdiction applies to them. This
project provides the tooling; it does not provide legal compliance.

## Supported versions

Pre-1.0: only the latest released version receives security fixes.
```

- [ ] **Step 3: `CONTRIBUTING.md`**

```markdown
# Contributing

## Dev setup

```bash
git clone https://github.com/slightlyhappy/modern-recruiter.git
cd modern-recruiter
pip install -e ".[dev,mcp,cli]"
pre-commit install
```

## Running tests

```bash
pytest tests/ -v -m "not smoke"   # fast unit tests
pytest tests/ -v                  # everything, including the embedding-model smoke test
```

Try the tool itself against the bundled synthetic corpus:

```bash
modern-recruiter ingest --corpus samples/
modern-recruiter chat --corpus samples/
```

## Style

`ruff` and `mypy` run in CI and via pre-commit. Run them locally before
pushing:

```bash
ruff check .
mypy resume_rag agent_resume
```

## Pull requests

Keep PRs focused — one change, one PR. Add or update tests for anything you
change. Never include real resumes, real API keys, or `.env` files in a
commit; `.gitignore` guards the obvious paths but review your diff anyway.
```

- [ ] **Step 4: `CODE_OF_CONDUCT.md`**

Write the standard Contributor Covenant v2.1 text, with the enforcement
contact set to: *"Report issues via GitHub's private vulnerability reporting
on this repo, or open a regular issue for non-sensitive conduct concerns."*
(Copy the official Contributor Covenant v2.1 text verbatim from
`https://www.contributor-covenant.org/version/2/1/code_of_conduct/` — like
the license, this is a standard document that should not be paraphrased.)

- [ ] **Step 5: `MAINTAINERS.md`**

```markdown
# Maintainers

| Name | GitHub | Areas |
|------|--------|-------|
| slightlyhappy | [@slightlyhappy](https://github.com/slightlyhappy) | Everything (sole maintainer) |

PRs and issues route to the maintainer(s) above — see `.github/CODEOWNERS`
for the mechanical enforcement of this.
```

- [ ] **Step 6: `.github/CODEOWNERS`**

```
* @slightlyhappy
```

- [ ] **Step 7: `CHANGELOG.md`**

```markdown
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
```

- [ ] **Step 8: Verify**

Run: `python -c "
import pathlib
for f in ['.gitignore','SECURITY.md','CONTRIBUTING.md','CODE_OF_CONDUCT.md','MAINTAINERS.md','.github/CODEOWNERS','CHANGELOG.md']:
    print(f, pathlib.Path(f).is_file())
"`
Expected: `True` for every path.

---

### Task 4: Threat model

**Files:**
- Create: `docs/THREAT_MODEL.md`

**Interfaces:** None — documentation only.

- [ ] **Step 1: Write `docs/THREAT_MODEL.md`**

```markdown
# Threat Model

## What data this tool touches

Resume text, names, emails, phone numbers, and employment history for every
document in the corpus folder you point it at. This data is parsed, chunked,
embedded, and indexed entirely on the machine running the tool.

## What leaves the machine, and when

- **Embeddings and search**: never leave the machine. The embedding model
  and the vector/BM25 index both run locally.
- **Chat completions**: the only network calls that carry resume content.
  Each chat turn sends the retrieved evidence chunks (not the whole corpus)
  plus the user's question to whichever LLM provider is configured. This is
  explicit and provider-driven — no chat calls happen with no provider set.
- **Fully local option**: if the configured provider is a local Ollama
  server, no resume content leaves the machine at all, at any stage.

## Trust boundaries

- **The LLM provider**: sees prompt content, which includes resume excerpts
  relevant to whatever question was asked, and the provider's own retention/
  training policy applies to that data once sent. Users choosing a provider
  are making that trust decision; this tool does not vet providers' policies
  for them.
- **The API key**: stored in `~/.modern-recruiter/config.json` with
  best-effort restrictive permissions (`0600` on POSIX; Windows ACLs differ
  and are not hardened by this tool). A compromised local account can read
  it. A compromised key lets an attacker make chat calls under the user's
  provider account/billing, but does not by itself expose the local corpus
  or index — those never touch the provider.
- **The local index**: plaintext-adjacent (Chroma + JSON/SQLite), unencrypted
  at rest, inside `<corpus>/.modern-recruiter/`. Anyone with filesystem
  access to that folder has the same access as to the source resumes
  themselves — the index is not a stronger secret than the corpus it's built
  from.
- **The MCP/HTTP server surfaces**: `mcp` runs over stdio (parent-process
  trust only). `serve` binds to loopback (`127.0.0.1`) by default and has no
  built-in authentication — do not expose it on a network interface without
  putting authentication in front of it yourself.

## Explicitly out of scope

- A compromised local machine. If the OS or user account running this tool
  is compromised, the attacker has the same access to resumes and the index
  that the tool itself has. This tool does not defend against that.
- Multi-tenant / multi-user deployments. This is a single-operator local
  tool; it has no user/access-control model.
- Vetting third-party LLM providers' data handling. That's a decision each
  user makes when they choose and configure a provider.
```

---

### Task 5: Type checking + pre-commit

**Files:**
- Modify: various — add type hints to public function signatures that are missing them (scoped to what mypy actually flags, not a speculative rewrite)
- Create: `.pre-commit-config.yaml`

**Interfaces:** None — internal type annotations only, no behavior change.

- [ ] **Step 1: Run mypy to see the current baseline**

Run: `mypy resume_rag agent_resume`
Expected: some number of errors (the codebase currently has partial type hints — `from __future__ import annotations` is used throughout, but not every function has a full signature). Record the count.

- [ ] **Step 2: Fix flagged issues**

For each error mypy reports, add the missing parameter/return type annotation
or fix the type mismatch at that exact location. Do not add annotations
anywhere mypy did not flag — this step is scoped strictly to what the
`[tool.mypy]` config from Task 1 (`ignore_missing_imports = true`,
`check_untyped_defs = true`) actually surfaces, not a speculative full-codebase
typing pass. Re-run `mypy resume_rag agent_resume` after each fix batch.

- [ ] **Step 3: Verify mypy passes clean**

Run: `mypy resume_rag agent_resume`
Expected: `Success: no issues found in N source files`.

- [ ] **Step 4: Create `.pre-commit-config.yaml`**

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.9
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format

  - repo: local
    hooks:
      - id: mypy
        name: mypy
        entry: mypy resume_rag agent_resume
        language: system
        pass_filenames: false
```

- [ ] **Step 5: Verify pre-commit runs clean**

Run: `pre-commit install && pre-commit run --all-files`
Expected: all hooks pass (ruff, ruff-format, mypy).

- [ ] **Step 6: Full regression check**

Run: `pytest tests/ -v -m "not smoke"`
Expected: all PASS — type-annotation fixes must not change runtime behavior.

---

### Task 6: CI — lint, type-check, tests, coverage gate, SAST, dependency scanning, release

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/codeql.yml`
- Create: `.github/workflows/release.yml`
- Create: `.github/ISSUE_TEMPLATE/bug_report.md`
- Create: `.github/ISSUE_TEMPLATE/feature_request.md`
- Create: `.github/PULL_REQUEST_TEMPLATE.md`
- Create: `.github/dependabot.yml`

**Interfaces:** None — CI config only.

- [ ] **Step 1: `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, windows-latest]
        python-version: ["3.10", "3.11", "3.12"]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Install
        run: pip install -e ".[dev,mcp,cli]"

      - name: Lint
        run: ruff check .

      - name: Type check
        run: mypy resume_rag agent_resume

      - name: Dependency vulnerability scan
        run: pip-audit --strict

      - name: Unit tests (fast, no model download)
        run: pytest tests/ -v -m "not smoke" --cov-fail-under=0

      - name: Smoke test (CPU-only, loads the real embedding model)
        env:
          RESUME_EMBED_DEVICE: cpu
        run: pytest tests/ -v -m smoke
```

(`--cov-fail-under=0` on the fast-unit-test run is deliberate — the real
coverage gate runs once, on the full suite including the smoke test, not
twice with an arbitrary split. Task 6 Step 2 below adds that real gate.)

- [ ] **Step 2: Add the real coverage gate**

Replace the `Smoke test` step above with:

```yaml
      - name: Full suite with coverage gate
        env:
          RESUME_EMBED_DEVICE: cpu
        run: pytest tests/ -v --cov-fail-under=60
```

(Threshold `60` is deliberately conservative and should be replaced with
whatever `pytest --cov` actually reports once Plans 1-3's tests are all
in place and passing — run `pytest tests/ --cov=resume_rag --cov=agent_resume
--cov-report=term-missing` locally first, read the real number, and set the
threshold at or just below it. Do not ship a threshold the suite doesn't
currently clear — that fails CI on the first push for no reason.)

- [ ] **Step 3: `.github/workflows/codeql.yml`**

```yaml
name: CodeQL

on:
  push:
    branches: [main]
  pull_request:
  schedule:
    - cron: "17 3 * * 1"

jobs:
  analyze:
    runs-on: ubuntu-latest
    permissions:
      security-events: write
    steps:
      - uses: actions/checkout@v4

      - uses: github/codeql-action/init@v3
        with:
          languages: python

      - uses: github/codeql-action/analyze@v3
```

- [ ] **Step 4: `.github/workflows/release.yml`**

```yaml
name: Release

on:
  push:
    tags:
      - "v*"

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Build
        run: |
          pip install build
          python -m build

      - name: Checksums
        run: |
          cd dist
          sha256sum * > SHA256SUMS

      - uses: actions/upload-artifact@v4
        with:
          name: dist
          path: |
            dist/*
            dist/SHA256SUMS

      # PyPI publish is intentionally not wired up yet — this project has not
      # registered a PyPI trusted publisher (OIDC) for
      # https://github.com/slightlyhappy/modern-recruiter. Once that's set up
      # at https://pypi.org/manage/project/modern-recruiter/settings/publishing/,
      # uncomment the job below. Until then, releases produce a downloadable,
      # checksummed build artifact on this workflow run and nothing more.
      #
      # publish:
      #   needs: build
      #   runs-on: ubuntu-latest
      #   environment: pypi
      #   permissions:
      #     id-token: write
      #   steps:
      #     - uses: actions/download-artifact@v4
      #       with:
      #         name: dist
      #         path: dist
      #     - uses: pypa/gh-action-pypi-publish@release/v1
```

- [ ] **Step 5: `.github/ISSUE_TEMPLATE/bug_report.md`**

```markdown
---
name: Bug report
about: Something isn't working
labels: bug
---

**What happened**

**What you expected**

**To reproduce**
1.
2.

**Environment**
- OS:
- Python version:
- `modern-recruiter` version (`pip show modern-recruiter`):
- Embedding device (CPU/CUDA):

**Logs**
Paste relevant output. Never paste real candidate data or API keys.
```

- [ ] **Step 6: `.github/ISSUE_TEMPLATE/feature_request.md`**

```markdown
---
name: Feature request
about: Suggest an idea
labels: enhancement
---

**What problem does this solve?**

**Proposed approach**

**Alternatives considered**
```

- [ ] **Step 7: `.github/PULL_REQUEST_TEMPLATE.md`**

```markdown
## Summary

## Test plan
- [ ] `pytest tests/ -v -m "not smoke"` passes
- [ ] `ruff check .` passes
- [ ] `mypy resume_rag agent_resume` passes
- [ ] No real resume data, API keys, or `.env` files in this diff
```

- [ ] **Step 8: `.github/dependabot.yml`**

```yaml
version: 2
updates:
  - package-ecosystem: "pip"
    directory: "/"
    schedule:
      interval: "weekly"
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule:
      interval: "weekly"
```

- [ ] **Step 9: Verify workflow YAML is well-formed**

Run: `python -c "
import yaml, pathlib
for f in pathlib.Path('.github/workflows').glob('*.yml'):
    yaml.safe_load(f.read_text())
    print(f, 'valid yaml')
"` (requires `pyyaml` — `pip install pyyaml` if not already present as a transitive dependency)
Expected: `valid yaml` printed for all three workflow files.

---

### Task 7: Verification gate, `git init`, and the one commit

**Files:** None created or modified — this task only runs checks and, if
they all pass, performs the git operations described in the Global
Constraints section above.

**Interfaces:** None.

**This is the only task in the entire 4-plan sequence that touches git.**
Every check below must pass before `git init` runs. If any check fails, stop,
fix the underlying issue (going back to whichever earlier plan/task owns that
file), and re-run the full gate from Step 1 — do not proceed to `git init`
with a known failure.

- [ ] **Step 1: No personal data**

Run:
```bash
grep -riE "bear systems" . --include=*.py --include=*.md --include=*.toml --include=*.json -r | grep -v HANDOFF.txt | grep -v docs/superpowers/
grep -rhoE "[a-zA-Z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|rediffmail)\.[a-z]+" . --include=*.py --include=*.md --include=*.json -r
grep -rhoE "\+?91[0-9]{10}|\b[0-9]{10}\b" . --include=*.py --include=*.md -r
```
Expected: zero output from all three (the first explicitly excludes `HANDOFF.txt` and this plan's own `docs/superpowers/` files, which are the historical record of de-branding work, not shipped product).

- [ ] **Step 2: No secrets**

Run:
```bash
grep -rE "sk-[a-zA-Z0-9]{20,}" . --include=*.py --include=*.md --include=*.json -r
find . -name ".env" -o -name "*.key" -o -name "*.pem"
```
Expected: zero output from both.

- [ ] **Step 3: No dev-machine paths**

Run: `grep -rniE "D:\\\\|DocumentsV2|WorkRelated" --include=*.py --include=*.md --include=*.toml -r . | grep -v HANDOFF.txt | grep -v docs/superpowers/`
Expected: zero output.

- [ ] **Step 4: No stray large or binary files**

Run: `find . -size +1M -not -path "./.git/*" -not -path "./.venv/*" -not -path "*/node_modules/*"`
Expected: zero output, or only expected build artifacts you recognize (e.g. nothing — `samples/` PDFs generated in Plan 3 should each be well under 1MB; if any sample file is unexpectedly large, regenerate it rather than committing it).

- [ ] **Step 5: Clean install works from a different directory**

Run (adjust for your shell — this example uses POSIX `venv` syntax; on
Windows PowerShell use `python -m venv C:\temp\mrtest; C:\temp\mrtest\Scripts\pip install .`):
```bash
python -m venv /tmp/mrtest
/tmp/mrtest/bin/pip install .
cd /tmp && /tmp/mrtest/bin/modern-recruiter --help
```
Expected: `modern-recruiter --help` prints the same subcommand list as every earlier run, from a directory with no relationship to the source tree — this is the concrete proof that Plan 1's corpus-root inversion actually works.

- [ ] **Step 6: Tests pass against the synthetic corpus only**

Run: `pytest tests/ -v`
Expected: full suite PASSes, including the smoke test against `samples/`.

- [ ] **Step 7: `git init` and the one commit**

Only after every check above passes:

```bash
git init
git add -A
git status
```

Review the `git status` output. Confirm it lists exactly the source tree
(no `.env`, no `__pycache__`, no `.modern-recruiter/`, no stray large files —
`.gitignore` from Task 3 should already exclude these, but this is the last
human-in-the-loop check before they'd become permanent history).

```bash
git commit -m "$(cat <<'EOF'
Initial public release: local-first resume RAG with MCP server

Candidate resumes are embedded and indexed entirely on the user's own
machine; only chat completions optionally reach a remote LLM provider,
and even that's avoidable with a local Ollama model. Ships a CLI
(init/ingest/chat/mcp/serve/eval/tools), an MCP stdio server, hybrid
dense+BM25+rerank retrieval, persistent decision memory, and a
synthetic sample corpus so the tool works out of the box with zero
real candidate data required.
EOF
)"
```

- [ ] **Step 8: Confirm the gate's final check**

Run: `git log --stat`
Expected: exactly one commit, and its file list contains no corpus files, no
data, nothing outside the source tree this plan sequence produced.

**This is the end of the 4-plan sequence.** The repository is now installable
from a clean environment, fully de-branded, tested against a synthetic
corpus, CI-gated (lint, types, security scan, dependency scan, coverage), and
has exactly one clean commit ready to push to
`github.com/slightlyhappy/modern-recruiter` whenever you choose to.
