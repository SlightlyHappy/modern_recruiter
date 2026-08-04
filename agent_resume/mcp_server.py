"""
MCP stdio server for Resume RAG tools.

Requires: pip install mcp   (targets the mcp 2.x MCPServer API)
Run (from Resumes, with PYTHONPATH=AI):
  python -m agent_resume.mcp_server

Claude / compatible hosts: point MCP config at this command. See mcp.example.json.

Tools return structured dicts, not JSON-encoded strings — hosts render them
natively and agents do not pay tokens for escaped quotes.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _ensure_path() -> None:
    ai_root = Path(__file__).resolve().parent.parent
    if str(ai_root) not in sys.path:
        sys.path.insert(0, str(ai_root))


INSTRUCTIONS = """Resume intelligence over the user's local candidate corpus.

Ground every claim in tool output. Rules that always apply:
- Never invent an email, employer, title, date, or metric. If it is not in the
  tool result, say "not evidenced".
- SUPPRESSED means the person was already contacted or blocklisted. Say so;
  do not present them as fresh outreach.
- prior_decision means this candidate was already judged. Confirm or overturn it
  explicitly and give the reason — never silently repeat or contradict it.
- features.* (years_experience, seniority, last_title, location) are heuristic
  extractions, not candidate claims. Resume text wins if they disagree.
- Critique fit to the mandate only. Never comment on protected attributes.

Typical flow: resume_status → mandate_from_jd / mandate_upsert →
resume_shortlist(mandate_id=...) → resume_candid for finalists →
resume_decide to persist each verdict so later sessions inherit it.

Do not read the raw PDFs yourself; these tools already index them.
"""


def main() -> None:
    _ensure_path()
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:
        print(
            f"MCP SDK not available ({exc}).\n"
            "Install with: pip install mcp\n"
            "Or use the JSON CLI: python -m agent_resume.cli …",
            file=sys.stderr,
        )
        raise SystemExit(2)

    from agent_resume import api

    mcp = MCPServer(
        name="modern-recruiter",
        title="Modern Recruiter",
        instructions=INSTRUCTIONS,
        version="0.1.0",
    )

    # -- retrieval ---------------------------------------------------------

    @mcp.tool()
    def resume_status() -> dict[str, Any]:
        """Index health, embed model/device, corpus counts, memory and mandates."""
        return api.resume_status()

    @mcp.tool()
    def resume_search(
        query: str,
        role: str = "",
        top_k: int = 8,
        mode: str = "search",
        mandate_id: str = "",
        full_text: bool = False,
        exclude_suppressed: bool = False,
    ) -> dict[str, Any]:
        """Hybrid BM25 + vector resume search. Returns evidence chunks with citations."""
        return api.resume_search(
            query,
            role=role or None,
            top_k=top_k,
            mode=mode,
            mandate_id=mandate_id or None,
            full_text=full_text,
            exclude_suppressed=exclude_suppressed,
        )

    @mcp.tool()
    def resume_candid(
        query: str,
        person: str = "",
        mandate: str = "",
        mandate_id: str = "",
        role: str = "",
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Evidence pack for a candid YES/NO/MAYBE fit call. You write the verdict."""
        return api.resume_candid(
            query,
            person=person or None,
            mandate=mandate or None,
            mandate_id=mandate_id or None,
            role=role or None,
            top_k=top_k,
        )

    @mcp.tool()
    def resume_shortlist(
        mandate: str = "",
        mandate_id: str = "",
        role: str = "",
        top_k: int = 10,
        exclude_suppressed: bool = False,
        exclude_decided: bool = False,
        min_years: int = 0,
        seniority: str = "",
    ) -> dict[str, Any]:
        """Evidence for an ADVANCE/HOLD/PASS shortlist, with deterministic pre-filters."""
        return api.resume_shortlist(
            mandate or None,
            mandate_id=mandate_id or None,
            role=role or None,
            top_k=top_k,
            exclude_suppressed=exclude_suppressed,
            exclude_decided=exclude_decided,
            min_years=min_years or None,
            seniority=seniority or None,
        )

    @mcp.tool()
    def resume_person(query: str, evidence_chunks: int = 4, mandate_id: str = "") -> dict[str, Any]:
        """One candidate: person card, locked evidence, and full decision history."""
        return api.resume_person(query, evidence_chunks=evidence_chunks, mandate_id=mandate_id or None)

    @mcp.tool()
    def resume_contacts(query: str, limit: int = 20) -> dict[str, Any]:
        """Contact / person lookup by name or email fragment."""
        return api.resume_contacts(query, limit=limit)

    @mcp.tool()
    def resume_coverage(role: str = "") -> dict[str, Any]:
        """Corpus coverage: people, email %, seniority mix, experience distribution."""
        return api.resume_coverage(role=role or None)

    @mcp.tool()
    def resume_explain(query: str, person: str, role: str = "") -> dict[str, Any]:
        """Why a person ranked where they did — per-arm dense/BM25/fusion/rerank positions."""
        return api.resume_explain(query, person, role=role or None)

    # -- memory (write side) ----------------------------------------------

    @mcp.tool()
    def resume_decide(
        person: str,
        verdict: str,
        reason: str = "",
        mandate_id: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        """Persist a verdict (ADVANCE/HOLD/PASS/YES/NO/MAYBE/HIRED/REJECTED/CONTACTED).

        Call this after every fit call so future sessions inherit the decision.
        """
        return api.resume_decide(
            person, verdict, reason=reason, mandate_id=mandate_id, actor=actor
        )

    @mcp.tool()
    def resume_note(person: str, text: str, actor: str = "agent") -> dict[str, Any]:
        """Attach a note to a person (call outcome, salary ask, availability)."""
        return api.resume_note(person, text, actor=actor)

    @mcp.tool()
    def resume_history(person: str, mandate_id: str = "") -> dict[str, Any]:
        """All prior decisions and notes for a person."""
        return api.resume_history(person, mandate_id=mandate_id)

    @mcp.tool()
    def resume_suppress_add(email: str, reason: str = "manual") -> dict[str, Any]:
        """Add an email to the local blocklist so it stops surfacing as fresh outreach."""
        return api.resume_suppress_add(email, reason=reason)

    # -- mandates ----------------------------------------------------------

    @mcp.tool()
    def mandate_from_jd(
        jd_text: str, title: str = "", role_folder: str = "", save: bool = True
    ) -> dict[str, Any]:
        """Parse a pasted job description into a structured, reusable mandate."""
        return api.mandate_from_jd(jd_text, title=title, role_folder=role_folder, save=save)

    @mcp.tool()
    def mandate_upsert(
        title: str,
        mandate_id: str = "",
        role_folder: str = "",
        description: str = "",
        must_have: list[str] | None = None,
        nice_have: list[str] | None = None,
        seniority: str = "",
        location: str = "",
        status: str = "open",
    ) -> dict[str, Any]:
        """Create or update a saved mandate so shortlists stay reproducible."""
        return api.mandate_upsert(
            title,
            mandate_id=mandate_id,
            role_folder=role_folder,
            description=description,
            must_have=must_have,
            nice_have=nice_have,
            seniority=seniority,
            location=location,
            status=status,
        )

    @mcp.tool()
    def mandate_list(status: str = "") -> dict[str, Any]:
        """List saved mandates."""
        return api.mandate_list(status=status)

    @mcp.tool()
    def mandate_get(mandate_id: str) -> dict[str, Any]:
        """Fetch one mandate plus its prompt block."""
        return api.mandate_get(mandate_id)

    @mcp.tool()
    def resume_scorecards() -> dict[str, Any]:
        """Built-in scoring rubrics to score candidates against."""
        return api.resume_scorecards()

    # -- ingest (async) ----------------------------------------------------

    @mcp.tool()
    def resume_ingest(reset: bool = False, folder: str = "") -> dict[str, Any]:
        """Start indexing new/changed PDFs in the background. Returns a job_id.

        Never blocks: poll resume_ingest_status until state is 'done'.
        """
        return api.resume_ingest(reset=reset, folder=folder or None, wait=False)

    @mcp.tool()
    def resume_ingest_status(job_id: str = "") -> dict[str, Any]:
        """Poll an ingest job. Omit job_id to list recent jobs."""
        return api.resume_ingest_status(job_id)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
