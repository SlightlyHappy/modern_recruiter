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
