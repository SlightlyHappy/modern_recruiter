# De-brand, Taxonomy Externalization, Synthetic Corpus & Tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove every trace of the origin company from the tree, replace the hardcoded UAV/aerospace/defence taxonomy and scorecards with a generic default (keeping the original domain content as an example pack, not deleting it), and ship a synthetic sample corpus with a real pytest suite so a stranger — and CI — can prove the tool works without any real candidate data.

**Architecture:** All origin-company strings become generic text (mechanical find/replace, one task). `resume_rag/taxonomy.py`'s `ROLE_ALIASES`/`SKILL_PATTERNS`/`QUERY_SYNONYMS` and `resume_rag/recruiter.py`'s `SCORECARDS` both move behind one new loader, `resume_rag/domain_pack.py`, which reads a JSON file (default generic pack shipped in the package; the original UAV/aerospace content preserved verbatim as an example pack under `examples/domain_packs/`) resolved via `RESUME_TAXONOMY_PATH` env var or `"taxonomy_path"` in the global config. `samples/` gets 8-12 fabricated resumes across the new generic taxonomy in mixed formats, `eval_set.json` is regenerated against them, and a pytest smoke test proves ingest → search → expected-candidate-ranks end to end.

**Tech Stack:** Python 3.10+, pytest, `python-docx` (already a dependency from Plan 2), `reportlab` + `Pillow` (new dev-only dependencies, for fixture generation only).

## Global Constraints

- **No git operations of any kind during this plan** — no `.git` yet, deliberately. No `git init`/`add`/`commit`. Final commit happens once, in Plan 4.
- **No candidate data, ever.** Every resume in `samples/` must be invented: fake names, `@example.com` addresses, `555-01xx` phone numbers. Never copy, reference, or draw phrasing from any real resume.
- **Never reference `D:\DocumentsV2.1\WorkRelated\Resumes`** in any file this plan touches or creates.
- Requires Plan 1 and Plan 2 complete (`config.configure()`, `agent_resume/main.py`, `sniff_kind`, `extract_docx_text`, `discover_role_folders` with flat-folder support all exist as written there).
- Verification command for this plan's core goal, run at the end: `grep -riE "bear systems|bearsystems" --include=*.py --include=*.md --include=*.toml -r . | grep -v HANDOFF.txt | grep -v docs/superpowers/` must return zero hits.
- Python >=3.10.

---

### Task 1: De-brand every origin-company string and dev-machine path

**Files:**
- Modify: `resume_rag/recruiter.py:15-18` (`SYSTEM_BASE`)
- Modify: `resume_rag/ui.py:102,107` (banner)
- Modify: `agent_resume/mcp_server.py:27,64,65` (`INSTRUCTIONS`, `MCPServer(name=..., title=...)`)
- Modify: `resume_rag/llm.py:98-99,263-264` (`X-Title`/`HTTP-Referer` headers, both `chat_openrouter` and `_stream_openrouter`)
- Modify: `resume_rag/__init__.py:1` (package docstring)
- Modify: `agent_resume/http_server.py:14-16,89,148` (dev-machine run instructions, `server_version`, `service` field)
- Delete: `resume_rag/README.md` (superseded by the top-level README written in Plan 4; its only content is a dev-machine install path that no longer applies after Plan 1)

**Interfaces:** None — pure string replacement, no signature or behavior changes.

- [ ] **Step 1: `resume_rag/recruiter.py`**

Replace:

```python
SYSTEM_BASE = """You are Bear Systems' internal recruiter — all-round, senior, commercially sharp.
You hire across functions: ops, manufacturing, engineering, sales, BD, product, finance,
HR, general management, defense/UAV, IoT, aerospace, campus, leadership, and anything else
that shows up in the corpus. You are not limited to "tech recruiting."
```

with:

```python
SYSTEM_BASE = """You are an internal recruiter — all-round, senior, commercially sharp.
You hire across functions: ops, manufacturing, engineering, sales, BD, product, finance,
HR, general management, IoT, campus, leadership, and anything else that shows up in
the corpus. You are not limited to "tech recruiting."
```

- [ ] **Step 2: `resume_rag/ui.py`**

Replace:

```python
        plain_print("  Bear Systems · Resume RAG")
```

with:

```python
        plain_print("  Modern Recruiter")
```

Replace:

```python
    title.append("Bear Systems", style="brand")
    title.append("  ·  ", style="muted")
    title.append("Resume RAG", style="bold white")
```

with:

```python
    title.append("Modern Recruiter", style="brand")
```

- [ ] **Step 3: `agent_resume/mcp_server.py`**

Replace:

```python
INSTRUCTIONS = """Bear Systems resume intelligence over the local candidate corpus.
```

with:

```python
INSTRUCTIONS = """Resume intelligence over the user's local candidate corpus.
```

Replace:

```python
    mcp = MCPServer(
        name="bear-resume-rag",
        title="Bear Systems Resume RAG",
        instructions=INSTRUCTIONS,
        version="2.0.0",
    )
```

with:

```python
    mcp = MCPServer(
        name="modern-recruiter",
        title="Modern Recruiter",
        instructions=INSTRUCTIONS,
        version="0.1.0",
    )
```

- [ ] **Step 4: `resume_rag/llm.py`**

In `chat_openrouter`, replace:

```python
        "HTTP-Referer": "https://www.bearsystems.in",
        "X-Title": "Bear Systems Resume RAG",
```

with:

```python
        "HTTP-Referer": "https://github.com/slightlyhappy/modern-recruiter",
        "X-Title": "Modern Recruiter",
```

In `_stream_openrouter`, replace the identical two lines the same way.

(There are two separate occurrences of this exact pair of lines — one in `chat_openrouter`, one in `_stream_openrouter`. Both must be changed; grep for `bearsystems.in` afterward to confirm both are gone.)

- [ ] **Step 5: `resume_rag/__init__.py`**

Replace:

```python
"""Bear Systems — multi-folder resume RAG (OpenRouter + Ollama Cloud)."""
```

with:

```python
"""Modern Recruiter — multi-folder resume RAG, local embeddings, your choice of LLM provider."""
```

- [ ] **Step 6: `agent_resume/http_server.py`**

Replace:

```python
Standard library only, deliberately: this machine has a fastapi/starlette
version conflict, and a hiring tool should not be hostage to a web framework's
dependency graph.

Run:
  cd D:\\DocumentsV2.1\\WorkRelated\\Resumes
  $env:PYTHONPATH = "$PWD\\AI"
  python -m agent_resume.http_server            # 127.0.0.1:8077
```

with:

```python
Standard library only, deliberately: a hiring tool that touches candidate PII
should not be hostage to a web framework's dependency graph or transitive
CVEs it doesn't control.

Run:
  modern-recruiter serve                         # 127.0.0.1:8077
```

Replace:

```python
    server_version = "BearResumeRAG/2.0"
```

with:

```python
    server_version = "ModernRecruiter/0.1"
```

Replace:

```python
                        "service": "bear-resume-rag",
```

with:

```python
                        "service": "modern-recruiter",
```

- [ ] **Step 7: Delete the stale package README**

Delete `resume_rag/README.md`.

- [ ] **Step 8: Verify**

Run: `grep -riE "bear systems|bearsystems" --include=*.py --include=*.md --include=*.toml -r . | grep -v HANDOFF.txt | grep -v docs/superpowers/`
Expected: no output (zero hits). `HANDOFF.txt` and this plan's own `docs/superpowers/` files are expected to still mention "Bear Systems" — they're the historical record of what was removed, not code shipped to users.

Run: `grep -rn "D:\\\\DocumentsV2\|WorkRelated" --include=*.py -r resume_rag agent_resume`
Expected: no output.

Run: `pytest tests/ -v`
Expected: all previously-written tests from Plan 1 and Plan 2 still PASS (this task only changes string literals, not logic).

---

### Task 2: Domain pack loader + externalize the role/skill taxonomy

**Files:**
- Create: `resume_rag/domain_pack.py`
- Create: `resume_rag/domain_packs/default.json`
- Create: `examples/domain_packs/aerospace_defence.json`
- Modify: `resume_rag/taxonomy.py`
- Modify: `pyproject.toml` (package-data)
- Test: `tests/test_domain_pack.py`
- Test: `tests/test_taxonomy.py`

**Interfaces:**
- Produces: `domain_pack.active_pack_path() -> Path`, `domain_pack.load_pack() -> dict`, `domain_pack.role_aliases() -> dict[str, list[str]]`, `domain_pack.skill_patterns() -> dict[str, list[str]]`, `domain_pack.query_synonyms() -> dict[str, list[str]]`, `domain_pack.scorecards() -> list[dict]` (this last one consumed by Task 3).
- Consumes: `user_config.load()` (Plan 1 Task 1).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_domain_pack.py`:

```python
import json

import pytest


@pytest.fixture(autouse=True)
def isolate_home(monkeypatch, tmp_path):
    monkeypatch.delenv("RESUME_TAXONOMY_PATH", raising=False)
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    yield


def test_load_pack_defaults_to_bundled_generic_pack():
    from resume_rag import domain_pack

    pack = domain_pack.load_pack()
    assert "operations" in pack["role_aliases"]
    assert "uav_pilot" not in pack["skill_patterns"]


def test_env_var_overrides_default_pack(monkeypatch, tmp_path):
    custom = tmp_path / "custom_pack.json"
    custom.write_text(
        json.dumps({"role_aliases": {"custom role": ["custom alias"]}, "skill_patterns": {}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("RESUME_TAXONOMY_PATH", str(custom))

    from resume_rag import domain_pack

    pack = domain_pack.load_pack()
    assert pack["role_aliases"] == {"custom role": ["custom alias"]}


def test_saved_config_path_used_when_no_env_var(tmp_path):
    from resume_rag import domain_pack, user_config

    custom = tmp_path / "saved_pack.json"
    custom.write_text(json.dumps({"role_aliases": {"x": ["y"]}}), encoding="utf-8")
    user_config.save({"taxonomy_path": str(custom)})

    pack = domain_pack.load_pack()
    assert pack["role_aliases"] == {"x": ["y"]}


def test_missing_or_corrupt_pack_falls_back_to_default(monkeypatch, tmp_path):
    monkeypatch.setenv("RESUME_TAXONOMY_PATH", str(tmp_path / "does_not_exist.json"))

    from resume_rag import domain_pack

    pack = domain_pack.load_pack()
    assert "operations" in pack["role_aliases"]


def test_aerospace_defence_example_pack_is_valid_json_with_expected_shape():
    from resume_rag import domain_pack

    pack_path = domain_pack.PACKAGE_DIR.parent / "examples" / "domain_packs" / "aerospace_defence.json"
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert "uav_pilot" in pack["skill_patterns"]
    assert any(c["id"] == "uav_pilot" for c in pack["scorecards"])
```

Create `tests/test_taxonomy.py`:

```python
def test_tag_text_uses_default_pack_skill_patterns():
    from resume_rag.taxonomy import tag_text

    tags = tag_text("Led operations and P&L for a manufacturing plant, managed a team of 40.")
    assert "ops_leadership" in tags
    assert "leadership" in tags


def test_role_boost_tags_matches_default_role_aliases():
    from resume_rag.taxonomy import role_boost_tags

    tags = role_boost_tags("Operations")
    assert "operations" in tags


def test_no_uav_terms_in_default_pack_tagging():
    from resume_rag.taxonomy import tag_text

    tags = tag_text("Experienced UAV test pilot with 500 flight hours on fixed wing drones.")
    assert "uav_pilot" not in tags  # that skill tag only exists in the example domain pack
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_domain_pack.py tests/test_taxonomy.py -v`
Expected: `ModuleNotFoundError: No module named 'resume_rag.domain_pack'`

- [ ] **Step 3: Create `resume_rag/domain_pack.py`**

```python
"""Loads the active domain pack: role aliases, skill patterns, query synonyms,
and scorecards. Ships with a generic default. Point RESUME_TAXONOMY_PATH (env
var) or "taxonomy_path" in ~/.modern-recruiter/config.json at any other
domain-pack JSON — see examples/domain_packs/ for a worked example built from
a real UAV/aerospace/defence recruiting taxonomy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import user_config

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_PACK_PATH = PACKAGE_DIR / "domain_packs" / "default.json"


def active_pack_path() -> Path:
    env = os.environ.get("RESUME_TAXONOMY_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    saved = (user_config.load().get("taxonomy_path") or "").strip()
    if saved:
        return Path(saved).expanduser()
    return DEFAULT_PACK_PATH


def load_pack() -> dict[str, Any]:
    path = active_pack_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("role_aliases", {})
        data.setdefault("skill_patterns", {})
        data.setdefault("query_synonyms", {})
        data.setdefault("scorecards", [])
        return data
    except Exception:
        return json.loads(DEFAULT_PACK_PATH.read_text(encoding="utf-8"))


def role_aliases() -> dict[str, list[str]]:
    return load_pack()["role_aliases"]


def skill_patterns() -> dict[str, list[str]]:
    return load_pack()["skill_patterns"]


def query_synonyms() -> dict[str, list[str]]:
    return load_pack()["query_synonyms"]


def scorecards() -> list[dict[str, Any]]:
    return load_pack()["scorecards"]
```

- [ ] **Step 4: Create `resume_rag/domain_packs/default.json`**

```json
{
  "role_aliases": {
    "operations": ["ops", "operations leadership", "director operations", "coo"],
    "software engineering": ["swe", "software engineer", "backend", "frontend", "full stack"],
    "sales": ["b2b sales", "business development", "bd", "account executive"],
    "product management": ["product manager", "pm", "product owner"],
    "finance": ["fp&a", "controller", "accounting", "finance manager"],
    "human resources": ["hr", "people ops", "talent", "recruiting"],
    "customer success": ["customer support", "account management", "client success"]
  },
  "skill_patterns": {
    "ops_leadership": [
      "\\boperations?\\b", "\\bp&l\\b", "\\bplant head\\b", "\\bsite head\\b",
      "\\bhead of operations\\b", "\\bdirector.*operations\\b", "\\bcoo\\b",
      "\\bsupply chain\\b", "\\blogistics\\b", "\\bcrisis\\b"
    ],
    "software_engineering": [
      "\\bpython\\b", "\\bjava\\b", "\\bjavascript\\b", "\\btypescript\\b", "\\breact\\b",
      "\\bnode\\.?js\\b", "\\baws\\b", "\\bkubernetes\\b", "\\bdocker\\b",
      "\\bmicroservices\\b", "\\bsql\\b", "\\bapi\\b"
    ],
    "b2b_sales": [
      "\\bb2b\\b", "\\bsales\\b", "\\bbusiness development\\b", "\\bchannel partner\\b",
      "\\bquota\\b", "\\bpipeline\\b", "\\benterprise sales\\b"
    ],
    "product_management": [
      "\\bproduct manager\\b", "\\bproduct owner\\b", "\\broadmap\\b",
      "\\buser stories\\b", "\\bstakeholder\\b", "\\bgo-to-market\\b"
    ],
    "finance": [
      "\\bfp&a\\b", "\\bbudget(ing)?\\b", "\\bforecast(ing)?\\b", "\\bp&l\\b",
      "\\baccounting\\b", "\\bcontroller\\b", "\\baudit\\b"
    ],
    "hr_talent": [
      "\\brecruit(ing|er)?\\b", "\\btalent acquisition\\b", "\\bonboarding\\b",
      "\\bhris\\b", "\\bpeople ops\\b"
    ],
    "leadership": [
      "\\bled\\b", "\\bmanaged\\b", "\\bteam of\\b", "\\bhead\\b", "\\bdirector\\b",
      "\\bvp\\b", "\\bchief\\b"
    ]
  },
  "query_synonyms": {
    "ops": ["operations", "head of operations"],
    "operations": ["ops", "head of operations"],
    "swe": ["software engineer", "developer"],
    "pm": ["product manager"],
    "bd": ["business development", "sales"]
  },
  "scorecards": [
    {
      "id": "greenfield_ops",
      "title": "Greenfield operations / plant or site leadership",
      "match": ["greenfield", "manufacturing plant", "plant head", "factory", "production plant", "capacity ramp"],
      "dimensions": [
        "Plant / manufacturing operations (production, yield, capacity)",
        "Greenfield or major site setup / ramp experience",
        "Supply chain, quality, production engineering",
        "Leadership span (plant head, P&L, large teams)"
      ]
    },
    {
      "id": "head_of_ops_general",
      "title": "Head of Operations / Director Ops (general)",
      "match": ["head of operations", "director of operations", "director ops", "hoo", "head of ops", "operations head", "coo"],
      "dimensions": [
        "End-to-end operations ownership (not only one project stream)",
        "Scale: multi-site, large teams, or material P&L / budget",
        "Process, vendors, logistics, or service delivery excellence",
        "Crisis / turnaround / scaling experience",
        "Cross-functional leadership with exec stakeholders",
        "Industry fit for the mandate named by the user"
      ]
    },
    {
      "id": "b2b_sales",
      "title": "B2B sales / BD / channel",
      "match": ["b2b", "sales", "business development", "channel partner", "quota", "enterprise sales", "bd role"],
      "dimensions": [
        "B2B / enterprise or channel sales evidence (not only retail/service)",
        "Quota, pipeline, wins, or revenue ownership",
        "Domain / buyer familiarity if user named an industry",
        "Seniority match (IC hunter vs manager vs head of sales)",
        "Contactability (email/phone) for outreach"
      ]
    },
    {
      "id": "software_engineering_ic",
      "title": "Software engineering (IC or lead)",
      "match": ["software engineer", "backend", "frontend", "full stack", "swe"],
      "dimensions": [
        "Languages/stack evidenced vs claimed",
        "System design / scale exposure if senior",
        "Ownership: shipped features vs coursework/tutorials only",
        "Seniority vs mandate (junior/mid/senior/staff)"
      ]
    },
    {
      "id": "general_ic_or_lead",
      "title": "General role fit (auto scorecard)",
      "match": [],
      "dimensions": [
        "Relevant domain experience for the mandate described",
        "Level / seniority match",
        "Evidence of ownership and outcomes (not only responsibilities lists)",
        "Leadership or IC depth as required by the question",
        "Contactability and red flags (SUPPRESSED, empty claims, thin PDF)"
      ]
    }
  ]
}
```

- [ ] **Step 5: Create `examples/domain_packs/aerospace_defence.json`**

This preserves the *original* UAV/aerospace/defence content exactly (nothing invented — copied from the pre-de-brand `resume_rag/taxonomy.py` and `resume_rag/recruiter.py`):

```json
{
  "role_aliases": {
    "head of operations": ["hoo", "operations", "ops leadership", "director operations"],
    "uav test pilot": ["uav pilot", "drone pilot", "rpas", "test pilot", "uav"],
    "uav technician": ["uav tech", "drone technician", "avionics tech", "uav maintenance"],
    "iot and embedded systems": ["iot", "embedded", "firmware", "mcu", "electronics"],
    "design_engineer_aerospace": ["aerospace design", "aero design", "cad aero", "aircraft design"],
    "b2b sales": ["b2b", "sales", "business development", "bd"]
  },
  "skill_patterns": {
    "military": [
      "\\bcolonel\\b", "\\blt\\.?\\s*col\\b", "\\bmajor\\b", "\\bcaptain\\b",
      "\\bwing commander\\b", "\\bsqn\\.?\\s*ldr\\b", "\\bindian army\\b", "\\bindian navy\\b",
      "\\bindian air force\\b", "\\biaf\\b", "\\bbsf\\b", "\\bcrpf\\b", "\\bveteran\\b",
      "\\bretd\\.?\\b", "\\bcounter[- ]insurgency\\b", "\\bunifil\\b", "\\bun mission\\b",
      "\\bcommanding officer\\b", "\\bgeneral staff\\b"
    ],
    "ops_leadership": [
      "\\boperations?\\b", "\\bp&l\\b", "\\bplant head\\b", "\\bsite head\\b",
      "\\bhead of operations\\b", "\\bdirector.*operations\\b", "\\bcoo\\b",
      "\\bsupply chain\\b", "\\blogistics\\b", "\\bcrisis\\b"
    ],
    "uav_pilot": [
      "\\buav\\b", "\\bdrone\\b", "\\brpas\\b", "\\bdgca\\b", "\\bremote pilot\\b",
      "\\btest pilot\\b", "\\bflight hours\\b", "\\bquadcopter\\b", "\\bfixed wing\\b"
    ],
    "uav_tech": [
      "\\bavionics\\b", "\\bmaintenance\\b", "\\bassembly\\b", "\\bcalibration\\b",
      "\\besc\\b", "\\bpropulsion\\b", "\\bground control\\b", "\\bgcs\\b"
    ],
    "embedded_iot": [
      "\\biot\\b", "\\bembedded\\b", "\\bfirmware\\b", "\\bstm32\\b", "\\besp32\\b",
      "\\bfreertos\\b", "\\bartik\\b", "\\bzephyr\\b", "\\bmicrocontroller\\b",
      "\\bi2c\\b", "\\bspi\\b", "\\buart\\b", "\\bmqtt\\b", "\\bc\\+\\+\\b", "\\brtos\\b",
      "\\barm cortex\\b", "\\bpcb\\b", "\\bsensor\\b"
    ],
    "aerospace_design": [
      "\\bcati?a\\b", "\\bsolidworks\\b", "\\bnx\\b", "\\bansys\\b", "\\bcfd\\b",
      "\\bfea\\b", "\\baerodynamic\\b", "\\bcomposite\\b", "\\bgd&t\\b",
      "\\baerospace\\b", "\\baircraft\\b", "\\bstructural\\b"
    ],
    "b2b_sales": [
      "\\bb2b\\b", "\\bsales\\b", "\\bbusiness development\\b", "\\bchannel partner\\b",
      "\\bquota\\b", "\\bpipeline\\b", "\\benterprise sales\\b", "\\bdrm\\b"
    ],
    "leadership": [
      "\\bled\\b", "\\bmanaged\\b", "\\bteam of\\b", "\\bhead\\b", "\\bdirector\\b",
      "\\bvp\\b", "\\bchief\\b"
    ]
  },
  "query_synonyms": {
    "uav": ["drone", "rpas", "unmanned"],
    "drone": ["uav", "rpas"],
    "iot": ["embedded", "firmware", "mcu"],
    "embedded": ["iot", "firmware", "stm32"],
    "hoo": ["head of operations", "operations head", "director operations"],
    "operations": ["ops", "head of operations"],
    "military": ["army", "navy", "air force", "veteran", "colonel", "commander"],
    "veteran": ["retd", "retired", "ex-serviceman", "military"],
    "pilot": ["uav pilot", "test pilot", "remote pilot"],
    "technician": ["tech", "maintenance", "avionics"]
  },
  "scorecards": [
    {
      "id": "greenfield_mfg_ops",
      "title": "Greenfield manufacturing / plant ops leadership",
      "match": ["greenfield", "manufacturing plant", "plant head", "factory", "production plant", "capacity ramp", "uav manufacturing", "drone manufacturing", "manufacturing hub"],
      "dimensions": [
        "Plant / manufacturing operations (production, yield, capacity)",
        "Greenfield or major plant setup / ramp experience",
        "Domain adjacency (UAV/defense/aerospace/auto/electronics mfg — not pure civil ICT)",
        "Supply chain, quality, production engineering",
        "Leadership span (plant head, P&L, large teams)",
        "India / regulated industry comfort if relevant"
      ]
    },
    {
      "id": "uav_pilot",
      "title": "UAV / drone pilot / flight ops",
      "match": ["uav pilot", "drone pilot", "test pilot", "rpas", "dgca", "flight hours"],
      "dimensions": [
        "Pilot / RPAS / flight hours / ratings evidenced",
        "UAV platforms and mission types",
        "Regulatory (DGCA etc.) if relevant",
        "Ops discipline / safety / training delivery if relevant"
      ]
    },
    {
      "id": "uav_tech",
      "title": "UAV technician / maintenance / assembly",
      "match": ["uav technician", "drone technician", "avionics", "uav maintenance", "drone repair"],
      "dimensions": [
        "Hands-on assembly / repair / avionics / maintenance",
        "Platform exposure",
        "Field vs lab vs factory fit",
        "Safety / documentation discipline if evidenced"
      ]
    },
    {
      "id": "aerospace_design",
      "title": "Aerospace / mechanical design engineering",
      "match": ["aerospace design", "design engineer", "catia", "solidworks", "cad", "structural", "aero design"],
      "dimensions": [
        "CAD / analysis tools evidenced",
        "Aerospace or adjacent product design (not only generic ME projects)",
        "Ownership of parts/systems vs coursework only",
        "Seniority vs mandate"
      ]
    }
  ]
}
```

- [ ] **Step 6: Rewrite `resume_rag/taxonomy.py`**

Replace the entire file with:

```python
"""Role/skill taxonomy for free tagging + query boosts.

Backed by the active domain pack (see resume_rag.domain_pack) — generic by
default, swappable for any domain via RESUME_TAXONOMY_PATH.
"""

from __future__ import annotations

import re
from typing import Iterable

from . import domain_pack

ROLE_ALIASES: dict[str, list[str]] = domain_pack.role_aliases()
SKILL_PATTERNS: dict[str, list[str]] = domain_pack.skill_patterns()
QUERY_SYNONYMS: dict[str, list[str]] = domain_pack.query_synonyms()


def tag_text(text: str) -> list[str]:
    low = text.lower()
    tags: list[str] = []
    for tag, patterns in SKILL_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, low, re.I):
                tags.append(tag)
                break
    return tags


def expand_query(query: str) -> str:
    words = re.findall(r"[a-z0-9+#.]+", query.lower())
    extra: list[str] = []
    for w in words:
        for syn in QUERY_SYNONYMS.get(w, []):
            if syn not in query.lower():
                extra.append(syn)
    if not extra:
        return query
    return query + " " + " ".join(extra)


def role_boost_tags(role_folder: str | None) -> list[str]:
    if not role_folder:
        return []
    key2 = role_folder.lower().replace("_", " ")
    for canon, aliases in ROLE_ALIASES.items():
        if canon in key2 or key2 in canon:
            return [canon] + aliases
    return [key2]


def score_taxonomy_overlap(query: str, tags: Iterable[str]) -> float:
    qtags = set(tag_text(query))
    ptags = set(tags or [])
    if not qtags or not ptags:
        return 0.0
    inter = len(qtags & ptags)
    return inter / max(len(qtags), 1)
```

- [ ] **Step 7: Add package data for the default pack**

In `pyproject.toml`, replace:

```toml
[tool.setuptools.package-data]
resume_rag = ["eval_set.json"]
```

with:

```toml
[tool.setuptools.package-data]
resume_rag = ["eval_set.json", "domain_packs/*.json"]
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `pytest tests/test_domain_pack.py tests/test_taxonomy.py -v`
Expected: all tests PASS.

Run: `pytest tests/ -v`
Expected: full suite from Plans 1-2 plus this task's new tests all PASS (nothing else imports `taxonomy.ROLE_ALIASES`/`SKILL_PATTERNS` at their own import time in a way that would break — `resume_rag/ingest.py` does `from .taxonomy import tag_text`, a function reference, unaffected).

---

### Task 3: Externalize `SCORECARDS` to the same domain pack

**Files:**
- Modify: `resume_rag/recruiter.py:144-292` (comment + `SCORECARDS` literal)
- Test: `tests/test_recruiter_scorecards.py`

**Interfaces:**
- Consumes: `domain_pack.scorecards()` (Task 2)
- Produces: `recruiter.SCORECARDS` unchanged type (`list[dict[str, Any]]`), `get_scorecard`/`list_scorecards` untouched — only where the list's *content* comes from changes.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_recruiter_scorecards.py
def test_scorecards_come_from_default_domain_pack():
    from resume_rag.recruiter import SCORECARDS

    ids = {c["id"] for c in SCORECARDS}
    assert "head_of_ops_general" in ids
    assert "uav_pilot" not in ids  # only in the aerospace_defence example pack


def test_get_scorecard_still_works():
    from resume_rag.recruiter import get_scorecard

    card = get_scorecard("b2b_sales")
    assert card is not None
    assert card["title"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_recruiter_scorecards.py -v`
Expected: FAILs — `SCORECARDS` still contains the hardcoded UAV-era list including `"uav_pilot"`, so `"uav_pilot" not in ids` is false.

- [ ] **Step 3: Edit `resume_rag/recruiter.py`**

Add near the top of the file, alongside the other imports:

```python
from . import domain_pack
```

Replace the comment and the entire `SCORECARDS = [...]` literal (from `# Scorecards — general + Bear-ish examples...` through the closing `]` of the list, i.e. everything between the imports and `def get_scorecard(...)`) with:

```python
# Scorecards come from the active domain pack — generic defaults, swappable
# for any domain via RESUME_TAXONOMY_PATH (see resume_rag.domain_pack).
SCORECARDS: list[dict[str, Any]] = domain_pack.scorecards()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_recruiter_scorecards.py -v`
Expected: PASS.

Run: `pytest tests/ -v`
Expected: full suite still green.

---

### Task 4: Synthetic sample corpus

**Files:**
- Create: `scripts/generate_samples.py` (dev-only generation script, not shipped as a runtime dependency path)
- Create: `samples/` (output: 8-12 fabricated resumes across role subfolders, mixed formats)
- Create: `samples/README.md`
- Modify: `pyproject.toml` (`[project.optional-dependencies]` — add a `dev` extra with `reportlab`, `Pillow`, `pytest`)

**Interfaces:**
- Produces: `samples/<role>/<name>.{pdf,docx,txt}` files consumed by Task 5's `eval_set.json` and Task 6's smoke test.

**Context:** This is generation tooling, run once by a maintainer to produce the checked-in fixtures — it is not part of the installed package's runtime behavior, so `reportlab`/`Pillow` are dev-only, not base dependencies.

- [ ] **Step 1: Add the `dev` extra to `pyproject.toml`**

In `[project.optional-dependencies]`, add:

```toml
dev = ["pytest", "reportlab", "Pillow"]
```

Run: `pip install -e ".[dev]"`

- [ ] **Step 2: Write `scripts/generate_samples.py`**

```python
"""Generate the synthetic sample resume corpus in samples/.

Run once, by a maintainer, whenever samples/ needs to change:
    python scripts/generate_samples.py

Every name, email, and phone number here is invented. Do not replace any of
this with real candidate data, ever.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas

SAMPLES_ROOT = Path(__file__).resolve().parent.parent / "samples"

# (role_folder, filename, format, full_text)
RESUMES: list[tuple[str, str, str, str]] = [
    (
        "Operations",
        "jordan_micallef",
        "pdf",
        "Jordan Micallef\njordan.micallef@example.com | 555-0101\n\n"
        "Head of Operations with 12 years leading multi-site manufacturing plants.\n"
        "Led a greenfield plant ramp from zero to full capacity in 14 months.\n"
        "Owned P&L for a 200-person operations team, supply chain, and logistics.\n",
    ),
    (
        "Operations",
        "casey_odonnell",
        "docx",
        "Casey O'Donnell\ncasey.odonnell@example.com | 555-0102\n\n"
        "Director of Operations, 9 years. Managed crisis response and turnaround\n"
        "for a mid-size logistics company. Cross-functional leadership with execs.\n",
    ),
    (
        "Software Engineering",
        "amara_okonkwo",
        "pdf",
        "Amara Okonkwo\namara.okonkwo@example.com | 555-0103\n\n"
        "Senior Software Engineer, 7 years. Python, React, AWS, Kubernetes.\n"
        "Led backend rearchitecture to microservices, shipped features end to end.\n",
    ),
    (
        "Software Engineering",
        "leo_fontaine",
        "txt",
        "Leo Fontaine\nleo.fontaine@example.com | 555-0104\n\n"
        "Full stack developer, 3 years. TypeScript, Node.js, SQL, Docker.\n"
        "Shipped and owned three production features from design to on-call.\n",
    ),
    (
        "Sales",
        "priya_venkatesh",
        "pdf",
        "Priya Venkatesh\npriya.venkatesh@example.com | 555-0105\n\n"
        "B2B enterprise sales, 10 years. Owned a $4M quota, built channel partner\n"
        "program, closed multi-year contracts with Fortune 500 accounts.\n",
    ),
    (
        "Sales",
        "marcus_webb",
        "docx",
        "Marcus Webb\nmarcus.webb@example.com | 555-0106\n\n"
        "Business development representative, 2 years. Built outbound pipeline,\n"
        "exceeded quota three quarters running, channel partner outreach.\n",
    ),
    (
        "Product",
        "hana_kobayashi",
        "txt",
        "Hana Kobayashi\nhana.kobayashi@example.com | 555-0107\n\n"
        "Senior Product Manager, 6 years. Owned roadmap for a B2B SaaS platform,\n"
        "ran go-to-market for two major releases, worked directly with stakeholders.\n",
    ),
    (
        "Finance",
        "diego_hernandez",
        "pdf",
        "Diego Hernandez\ndiego.hernandez@example.com | 555-0108\n\n"
        "FP&A Manager, 8 years. Owned annual budgeting and forecasting for a\n"
        "$50M business unit, led audit prep, built the financial planning model.\n",
    ),
    (
        "Human Resources",
        "fatima_alsayed",
        "docx",
        "Fatima Al-Sayed\nfatima.alsayed@example.com | 555-0109\n\n"
        "Talent Acquisition Lead, 5 years. Built recruiting pipeline and onboarding\n"
        "process for a 300-person company, owns the HRIS rollout.\n",
    ),
    (
        "Software Engineering",
        "noah_bergstrom",
        "pdf",
        "Noah Bergstrom\nnoah.bergstrom@example.com | 555-0110\n\n"
        "Staff Software Engineer, 11 years. Java, distributed systems, API design.\n"
        "Led system design for a service handling 50k requests/sec, mentored 6 engineers.\n",
    ),
]

# One image-only PDF: a page rendered as a picture, no extractable text layer,
# so ingest's "N files had no extractable text" reporting has something real to catch.
SCANNED_ROLE = "Operations"
SCANNED_NAME = "scanned_no_text_layer"


def _write_pdf(path: Path, text: str) -> None:
    c = canvas.Canvas(str(path))
    y = 800
    for line in text.splitlines():
        c.drawString(72, y, line)
        y -= 18
    c.save()


def _write_docx(path: Path, text: str) -> None:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(str(path))


def _write_txt(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _write_scanned_image_pdf(path: Path) -> None:
    img = Image.new("RGB", (600, 800), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "This resume is a picture, not real text.", fill="black")
    img_path = path.with_suffix(".png")
    img.save(img_path)

    c = canvas.Canvas(str(path))
    c.drawImage(str(img_path), 0, 0, width=600, height=800)
    c.save()
    img_path.unlink()


def main() -> None:
    for role, name, fmt, text in RESUMES:
        folder = SAMPLES_ROOT / role
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.{fmt}"
        if fmt == "pdf":
            _write_pdf(path, text)
        elif fmt == "docx":
            _write_docx(path, text)
        else:
            _write_txt(path, text)
        print(f"wrote {path}")

    scanned_folder = SAMPLES_ROOT / SCANNED_ROLE
    scanned_folder.mkdir(parents=True, exist_ok=True)
    scanned_path = scanned_folder / f"{SCANNED_NAME}.pdf"
    _write_scanned_image_pdf(scanned_path)
    print(f"wrote {scanned_path} (image-only, no text layer)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run the generator**

Run: `python scripts/generate_samples.py`
Expected: prints 11 `wrote ...` lines (10 real resumes + 1 scanned image-only PDF) and `samples/` now contains role subfolders (`Operations/`, `Software Engineering/`, `Sales/`, `Product/`, `Finance/`, `Human Resources/`) with the corresponding files.

- [ ] **Step 4: Write `samples/README.md`**

```markdown
# Sample corpus

Every resume in this folder is **entirely fabricated** for testing and demos:
invented names, `@example.com` addresses, `555-01xx` phone numbers. None of
this is, or is derived from, a real person's data.

Generated by `scripts/generate_samples.py`. Regenerate with:

    python scripts/generate_samples.py

Mixed formats on purpose (PDF, DOCX, TXT, and one image-only PDF with no
text layer) so ingest's format coverage and its "no extractable text"
reporting both have something real to exercise.

Point `modern-recruiter ingest --corpus samples/` at this folder to try the
tool without needing your own resumes first.
```

- [ ] **Step 5: Verify no real data leaked in**

Run: `grep -rE "@(gmail|yahoo|outlook|hotmail)\.[a-z]+" samples/`
Expected: no output (every address is `@example.com`).

---

### Task 5: Regenerate `eval_set.json` against the sample corpus

**Files:**
- Modify: `resume_rag/eval_set.json`

**Interfaces:**
- Consumes: `samples/` (Task 4)
- Produces: same schema as before (`id`, `type: contact|search`, `query`, `expectations`) — consumed by `resume_rag/eval_run.py` (unmodified by this plan) and Task 6's smoke test.

- [ ] **Step 1: Write the new `eval_set.json`**

```json
[
  {
    "id": "search_ops_greenfield",
    "type": "search",
    "query": "who has led a greenfield manufacturing plant ramp",
    "expectations": {
      "top_k": 5,
      "expected_names": ["Jordan Micallef"]
    }
  },
  {
    "id": "search_swe_python_aws",
    "type": "search",
    "query": "senior backend engineer with Python and AWS experience",
    "expectations": {
      "top_k": 5,
      "expected_names": ["Amara Okonkwo"]
    }
  },
  {
    "id": "search_b2b_sales_quota",
    "type": "search",
    "query": "enterprise B2B sales rep who owns a large quota",
    "expectations": {
      "top_k": 5,
      "expected_names": ["Priya Venkatesh"]
    }
  },
  {
    "id": "search_fpa_budgeting",
    "type": "search",
    "query": "FP&A manager who owns budgeting and forecasting",
    "expectations": {
      "top_k": 5,
      "expected_names": ["Diego Hernandez"]
    }
  },
  {
    "id": "contact_hana_kobayashi",
    "type": "contact",
    "query": "Hana Kobayashi",
    "expectations": {
      "expected_email": "hana.kobayashi@example.com"
    }
  }
]
```

- [ ] **Step 2: Verify it's valid JSON**

Run: `python -c "import json; json.load(open('resume_rag/eval_set.json')); print('valid')"`
Expected: prints `valid`.

---

### Task 6: pytest suite — unit + smoke, CPU-only

**Files:**
- Create: `tests/test_identity.py`
- Create: `tests/test_chunking.py`
- Create: `tests/test_smoke_ingest_search.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Consumes: `samples/` (Task 4), `resume_rag/eval_set.json` (Task 5), `config.configure()` (Plan 1), `agent_resume.main` `ingest` dispatch (Plan 1 Task 6).

- [ ] **Step 1: Create `tests/conftest.py`**

```python
"""Shared fixtures: every test gets an isolated ~/.modern-recruiter and a
guarantee that resume_rag.config's module-global corpus state doesn't leak
between tests that don't explicitly ask for it.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_global_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RESUME_CORPUS", raising=False)
    monkeypatch.delenv("RESUME_TAXONOMY_PATH", raising=False)
    yield
```

(This centralizes the isolation fixture every earlier test file in Plans 1-3 redefined locally. It is safe to leave those local `autouse=True` fixtures in place too — pytest runs all applicable autouse fixtures, redundant `monkeypatch.setenv` calls to the same value are harmless.)

- [ ] **Step 2: `tests/test_identity.py`**

```python
def test_person_id_is_stable_for_same_email():
    from resume_rag.identity import person_id

    a = person_id("jordan.micallef@example.com", "", "Jordan Micallef", "Operations")
    b = person_id("jordan.micallef@example.com", "", "Jordan Micallef", "Operations")
    assert a == b


def test_person_id_differs_for_different_people():
    from resume_rag.identity import person_id

    a = person_id("jordan.micallef@example.com", "", "Jordan Micallef", "Operations")
    b = person_id("casey.odonnell@example.com", "", "Casey O'Donnell", "Operations")
    assert a != b


def test_normalize_email_lowercases_and_strips():
    from resume_rag.identity import normalize_email

    assert normalize_email("  Jordan.Micallef@EXAMPLE.com  ") == "jordan.micallef@example.com"


def test_resolve_name_prefers_csv_name_over_text_guess():
    from resume_rag.identity import resolve_name

    name = resolve_name(
        text_guess="J Micallef",
        filename="resume.pdf",
        csv_name="Jordan Micallef",
        email="jordan.micallef@example.com",
    )
    assert name == "Jordan Micallef"
```

- [ ] **Step 3: `tests/test_chunking.py`**

```python
def test_chunk_text_short_text_returns_single_chunk():
    from resume_rag.extract import chunk_text

    chunks = chunk_text("Jordan Micallef, Head of Operations.")
    assert len(chunks) == 1


def test_chunk_text_long_text_splits_with_overlap():
    from resume_rag.extract import chunk_text

    long_text = ("Sentence number %d about operations leadership. " % i for i in range(400))
    text = "".join(long_text)
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1
    # consecutive chunks share content at the boundary (the overlap)
    assert chunks[0][-20:] in text
    assert chunks[1][:20] in text


def test_chunk_text_empty_string_returns_no_chunks():
    from resume_rag.extract import chunk_text

    assert chunk_text("") == []


def test_chunk_text_prefers_paragraph_boundary():
    from resume_rag.extract import chunk_text

    text = "A" * 400 + "\n\n" + "B" * 400
    chunks = chunk_text(text, chunk_size=420, overlap=20)
    assert chunks[0].strip().endswith("A")
```

- [ ] **Step 4: `tests/test_smoke_ingest_search.py`**

```python
"""End-to-end: ingest the synthetic sample corpus, then search, and confirm
the expected candidate shows up in the top-k results per eval_set.json.

This is the one test in the suite that actually loads the embedding model —
CPU-only, no CUDA required — so it is slower than the rest of the suite.
Mark it explicitly so CI can still run the fast unit tests separately if needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
EVAL_SET_PATH = Path(__file__).resolve().parent.parent / "resume_rag" / "eval_set.json"


@pytest.mark.smoke
def test_ingest_then_search_finds_expected_candidates(tmp_path):
    import shutil

    corpus = tmp_path / "corpus"
    shutil.copytree(SAMPLES_DIR, corpus)

    from resume_rag import config

    config.configure(corpus_root=corpus)

    from resume_rag.ingest import main as ingest_main

    exit_code = ingest_main(["--corpus", str(corpus)])
    assert exit_code == 0

    from resume_rag.hybrid import BM25Index
    from resume_rag.rerank import Reranker
    from resume_rag.retrieve import retrieve_pipeline
    from resume_rag.store import Embedder, get_collection

    embedder = Embedder()
    embedder.setup()
    collection = get_collection(reset=False)
    bm25 = BM25Index()
    bm25.load()
    reranker = Reranker()

    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    search_cases = [c for c in eval_set if c["type"] == "search"]
    assert search_cases, "eval_set.json must contain at least one search case"

    for case in search_cases:
        results = retrieve_pipeline(
            query=case["query"],
            collection=collection,
            bm25=bm25,
            embedder=embedder,
            reranker=reranker,
            top_k=case["expectations"]["top_k"],
        )
        names = {r.get("candidate_name") or r.get("name") for r in results}
        expected = set(case["expectations"]["expected_names"])
        assert expected & names, (
            f"case {case['id']!r}: expected one of {expected} in top-"
            f"{case['expectations']['top_k']} results, got {names}"
        )
```

**Note for the implementer:** `retrieve_pipeline`'s exact parameter names and return-item shape (`candidate_name` vs `name`) must match `resume_rag/retrieve.py`'s real signature — read that file before running this step, since it was written before this plan and its signature was not re-verified as part of this plan's research. If the signature differs, adjust the call to match; the assertions (expected candidate name appears in top-k) are what must hold, not this exact call shape.

- [ ] **Step 5: Register the `smoke` marker**

In `pyproject.toml`, add (or extend) `[tool.pytest.ini_options]`:

```toml
[tool.pytest.ini_options]
markers = [
    "smoke: end-to-end tests that load the real embedding model (slower, CPU-only in CI)",
]
```

- [ ] **Step 6: Run the fast unit tests**

Run: `pytest tests/ -v -m "not smoke"`
Expected: all PASS, runs in well under a minute (no model loading).

- [ ] **Step 7: Run the full suite including the smoke test**

Run: `pytest tests/ -v`
Expected: all PASS, including `test_ingest_then_search_finds_expected_candidates` (this run downloads the embedding model on first execution if not already cached — expect it to take longer the first time).

- [ ] **Step 8: Verify CPU fallback explicitly**

Run: `RESUME_EMBED_DEVICE=cpu pytest tests/test_smoke_ingest_search.py -v` (PowerShell: `$env:RESUME_EMBED_DEVICE="cpu"; pytest tests/test_smoke_ingest_search.py -v`)
Expected: PASS — confirms the pipeline works with no CUDA involved at all, which is what CI will run under in Plan 4.

- [ ] **Step 9: Mark task complete**

No git commit (Global Constraints — no `.git` yet). Confirm every checkbox above is checked, `pytest tests/ -v` is fully green, and move to Plan 4.
