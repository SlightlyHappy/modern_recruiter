"""
JSON CLI for agents.

Prefer the MCP server or the HTTP wrapper for real agent work: this CLI reloads
the embedder and index on every invocation (seconds), while a server pays that
cost once. Keep using it for scripting, cron, and debugging.

  python -m agent_resume.cli list
  python -m agent_resume.cli status
  python -m agent_resume.cli search --query "UAV plant ops" --role "Head of Operations"
  python -m agent_resume.cli candid --person "Gaurav Saxena" --mandate "greenfield UAV manufacturing HoO"
  python -m agent_resume.cli shortlist --mandate-id hoo_uav --exclude-suppressed --min-years 10
  python -m agent_resume.cli contacts --query "Komal"
  python -m agent_resume.cli person --query "Atul Dengri"
  python -m agent_resume.cli explain --query "greenfield plant" --person "Atul Dengri"
  python -m agent_resume.cli decide --person "Atul Dengri" --verdict PASS --reason "no greenfield evidence"
  python -m agent_resume.cli note --person "Atul Dengri" --text "Asked for 45L"
  python -m agent_resume.cli history --person "Atul Dengri"
  python -m agent_resume.cli mandate-from-jd --file jd.txt --role-folder "Head of Operations"
  python -m agent_resume.cli mandate-list
  python -m agent_resume.cli coverage
  python -m agent_resume.cli ingest --wait
  python -m agent_resume.cli ingest-status --job-id ingest_20260728_...
  python -m agent_resume.cli call resume_search '{"query":"..."}'
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _out(data: dict) -> int:
    # Windows consoles default to cp1252; resume text is full of non-cp1252
    # characters (curly quotes, en dashes, names). Force UTF-8 so piping the
    # JSON never dies on an encoding error mid-record.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    json.dump(data, sys.stdout, ensure_ascii=False, indent=2, default=str)
    sys.stdout.write("\n")
    return 0 if data.get("ok", True) else 1


def main(argv: list[str] | None = None) -> int:
    ai_root = Path(__file__).resolve().parent.parent
    if str(ai_root) not in sys.path:
        sys.path.insert(0, str(ai_root))

    from agent_resume.api import TOOL_SPECS, dispatch

    parser = argparse.ArgumentParser(description="Agent Resume RAG tools (JSON out)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List tool specs")
    sub.add_parser("status")
    sub.add_parser("scorecards")

    p = sub.add_parser("search")
    p.add_argument("--query", "-q", required=True)
    p.add_argument("--role", default=None)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--mode", default="search", choices=["search", "candid", "shortlist"])
    p.add_argument("--mandate-id", default=None)
    p.add_argument("--full-text", action="store_true")
    p.add_argument("--exclude-suppressed", action="store_true")

    p = sub.add_parser("candid")
    p.add_argument("--query", "-q", default="")
    p.add_argument("--person", default=None)
    p.add_argument("--mandate", default=None)
    p.add_argument("--mandate-id", default=None)
    p.add_argument("--role", default=None)
    p.add_argument("--top-k", type=int, default=8)

    p = sub.add_parser("shortlist")
    p.add_argument("--mandate", "-m", default=None)
    p.add_argument("--mandate-id", default=None)
    p.add_argument("--role", default=None)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--exclude-suppressed", action="store_true")
    p.add_argument("--exclude-decided", action="store_true")
    p.add_argument("--min-years", type=int, default=None)
    p.add_argument("--seniority", default=None)

    p = sub.add_parser("contacts")
    p.add_argument("--query", "-q", required=True)
    p.add_argument("--limit", type=int, default=20)

    p = sub.add_parser("person")
    p.add_argument("--query", "-q", required=True)
    p.add_argument("--evidence-chunks", type=int, default=4)
    p.add_argument("--mandate-id", default=None)

    p = sub.add_parser("coverage")
    p.add_argument("--role", default=None)

    p = sub.add_parser("explain")
    p.add_argument("--query", "-q", required=True)
    p.add_argument("--person", required=True)
    p.add_argument("--role", default=None)

    # -- memory
    p = sub.add_parser("decide")
    p.add_argument("--person", required=True)
    p.add_argument("--verdict", required=True)
    p.add_argument("--reason", default="")
    p.add_argument("--mandate-id", default="")
    p.add_argument("--actor", default="cli")

    p = sub.add_parser("note")
    p.add_argument("--person", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--actor", default="cli")

    p = sub.add_parser("history")
    p.add_argument("--person", required=True)
    p.add_argument("--mandate-id", default="")

    p = sub.add_parser("suppress-add")
    p.add_argument("--email", required=True)
    p.add_argument("--reason", default="manual")

    # -- mandates
    p = sub.add_parser("mandate-upsert")
    p.add_argument("--title", required=True)
    p.add_argument("--mandate-id", default="")
    p.add_argument("--role-folder", default="")
    p.add_argument("--description", default="")
    p.add_argument("--must-have", action="append", default=[])
    p.add_argument("--nice-have", action="append", default=[])
    p.add_argument("--seniority", default="")
    p.add_argument("--location", default="")
    p.add_argument("--status", default="open")

    p = sub.add_parser("mandate-list")
    p.add_argument("--status", default="")

    p = sub.add_parser("mandate-get")
    p.add_argument("--mandate-id", required=True)

    p = sub.add_parser("mandate-from-jd")
    p.add_argument("--file", default=None, help="Path to a JD text file")
    p.add_argument("--text", default=None, help="JD text inline")
    p.add_argument("--title", default="")
    p.add_argument("--role-folder", default="")
    p.add_argument("--no-save", action="store_true")

    # -- ingest
    p = sub.add_parser("ingest")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--folder", default=None)
    p.add_argument("--wait", action="store_true", help="Block until the job finishes")

    p = sub.add_parser("ingest-status")
    p.add_argument("--job-id", default="")

    p = sub.add_parser("call", help="dispatch by name + JSON args")
    p.add_argument("name")
    p.add_argument("json_args", nargs="?", default="{}")

    args = parser.parse_args(argv)
    c = args.cmd

    if c == "list":
        return _out({"ok": True, "tools": TOOL_SPECS})
    if c == "status":
        return _out(dispatch("resume_status"))
    if c == "scorecards":
        return _out(dispatch("resume_scorecards"))
    if c == "search":
        return _out(
            dispatch(
                "resume_search",
                {
                    "query": args.query,
                    "role": args.role,
                    "top_k": args.top_k,
                    "mode": args.mode,
                    "mandate_id": args.mandate_id,
                    "full_text": args.full_text,
                    "exclude_suppressed": args.exclude_suppressed,
                },
            )
        )
    if c == "candid":
        return _out(
            dispatch(
                "resume_candid",
                {
                    "query": args.query or args.mandate or args.person or "",
                    "person": args.person,
                    "mandate": args.mandate,
                    "mandate_id": args.mandate_id,
                    "role": args.role,
                    "top_k": args.top_k,
                },
            )
        )
    if c == "shortlist":
        return _out(
            dispatch(
                "resume_shortlist",
                {
                    "mandate": args.mandate,
                    "mandate_id": args.mandate_id,
                    "role": args.role,
                    "top_k": args.top_k,
                    "exclude_suppressed": args.exclude_suppressed,
                    "exclude_decided": args.exclude_decided,
                    "min_years": args.min_years,
                    "seniority": args.seniority,
                },
            )
        )
    if c == "contacts":
        return _out(dispatch("resume_contacts", {"query": args.query, "limit": args.limit}))
    if c == "person":
        return _out(
            dispatch(
                "resume_person",
                {
                    "query": args.query,
                    "evidence_chunks": args.evidence_chunks,
                    "mandate_id": args.mandate_id,
                },
            )
        )
    if c == "coverage":
        return _out(dispatch("resume_coverage", {"role": args.role}))
    if c == "explain":
        return _out(
            dispatch("resume_explain", {"query": args.query, "person": args.person, "role": args.role})
        )
    if c == "decide":
        return _out(
            dispatch(
                "resume_decide",
                {
                    "person": args.person,
                    "verdict": args.verdict,
                    "reason": args.reason,
                    "mandate_id": args.mandate_id,
                    "actor": args.actor,
                },
            )
        )
    if c == "note":
        return _out(
            dispatch("resume_note", {"person": args.person, "text": args.text, "actor": args.actor})
        )
    if c == "history":
        return _out(
            dispatch("resume_history", {"person": args.person, "mandate_id": args.mandate_id})
        )
    if c == "suppress-add":
        return _out(dispatch("resume_suppress_add", {"email": args.email, "reason": args.reason}))
    if c == "mandate-upsert":
        return _out(
            dispatch(
                "mandate_upsert",
                {
                    "title": args.title,
                    "mandate_id": args.mandate_id,
                    "role_folder": args.role_folder,
                    "description": args.description,
                    "must_have": args.must_have or None,
                    "nice_have": args.nice_have or None,
                    "seniority": args.seniority,
                    "location": args.location,
                    "status": args.status,
                },
            )
        )
    if c == "mandate-list":
        return _out(dispatch("mandate_list", {"status": args.status}))
    if c == "mandate-get":
        return _out(dispatch("mandate_get", {"mandate_id": args.mandate_id}))
    if c == "mandate-from-jd":
        text = args.text or ""
        if args.file:
            try:
                text = Path(args.file).read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                return _out({"ok": False, "error": f"cannot_read_file:{exc}"})
        if not text.strip():
            return _out({"ok": False, "error": "provide --file or --text"})
        return _out(
            dispatch(
                "mandate_from_jd",
                {
                    "jd_text": text,
                    "title": args.title,
                    "role_folder": args.role_folder,
                    "save": not args.no_save,
                },
            )
        )
    if c == "ingest":
        return _out(
            dispatch(
                "resume_ingest",
                {"reset": args.reset, "folder": args.folder, "wait": args.wait},
            )
        )
    if c == "ingest-status":
        return _out(dispatch("resume_ingest_status", {"job_id": args.job_id}))
    if c == "call":
        try:
            raw = json.loads(args.json_args)
        except json.JSONDecodeError as exc:
            return _out({"ok": False, "error": f"bad_json:{exc}"})
        return _out(dispatch(args.name, raw))
    return _out({"ok": False, "error": "unknown_cmd"})


if __name__ == "__main__":
    raise SystemExit(main())
