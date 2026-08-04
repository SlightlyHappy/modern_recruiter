"""
Terminal resume RAG — hybrid search, candid all-round recruiter, Rich UI.

Usage:
  python -m resume_rag.chat
  python -m resume_rag.chat --mode candid -q "Is Atul Dengri good for greenfield UAV HoO?"
  python -m resume_rag.chat --mode shortlist -q "shortlist HoO manufacturing leaders with email"
  python -m resume_rag.chat --mandate hoo_uav
  python -m resume_rag.chat --mode coverage
  python -m resume_rag.chat --no-color --no-stream
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime

from . import config
from . import mandates as M
from . import memory
from . import ui
from .extract import discover_role_folders, load_contacts_from_csvs
from .hybrid import BM25Index, resolve_role_folder
from .llm import chat_with_failover, stream_with_failover
from .persons import coverage_report, format_person_card, load_persons, search_persons
from .recruiter import build_prompt, detect_mode, resolve_people_from_question
from .rerank import Reranker
from .retrieve import (
    items_to_context,
    pack_people_evidence,
    retrieve_person_first,
    retrieve_pipeline,
)
from .store import Embedder, get_collection
from .suppress import load_suppress

HELP = """
# Resume RAG commands

| Command | Action |
|---------|--------|
| `/help` | This help |
| `/status` | Services + corpus dashboard |
| `/roles` | List role folders |
| `/role <name>` | Filter to folder (fuzzy) · `/role all` clears |
| `/mode search\\|candid\\|shortlist\\|contact\\|compare\\|coverage` | Switch mode |
| `/contacts <q>` | Contact / person lookup |
| `/coverage` | Corpus stats |
| `/why <name>` | Why did this person rank there? (per-arm scores) |
| `/decide <name> <VERDICT> [reason]` | Persist a verdict |
| `/note <name> <text>` | Attach a note to a person |
| `/history <name>` | Prior decisions + notes |
| `/mandates` · `/mandate <id>` | List / activate a saved mandate |
| `/export [md\\|csv]` | Write the last answer to AI_exports/ |
| `/clear` | Forget conversation context |
| `/reindex` · `/eval` | Ingest · run eval suite |
| `/exit` | Quit |

**Modes**
- `search` — candid briefing on people/skills
- `candid` — YES/NO/MAYBE fit call (auto on "is he good for…")
- `shortlist` — ADVANCE / HOLD / PASS list
- `contact` — email/phone lookup (no LLM)
- `compare` — side-by-side, pick a winner
- `coverage` — corpus stats (no LLM)

Follow-ups keep context: "what about his logistics experience?" resolves against
the last people discussed. Verdicts you `/decide` are remembered across sessions.
"""

MODES = {"search", "candid", "shortlist", "contact", "compare", "coverage"}
MAX_TURNS = 6


def load_contacts() -> dict:
    if config.CONTACTS_PATH.is_file():
        try:
            return json.loads(config.CONTACTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return load_contacts_from_csvs()


def contacts_lookup(query: str, contacts: dict, persons: dict) -> str:
    hits = search_persons(persons, query, limit=20)
    if hits:
        return "Person store matches:\n" + "\n".join(format_person_card(p) for p in hits)
    q = query.lower().strip()
    out = []
    for email, rec in (contacts.get("by_email") or {}).items():
        blob = f"{rec.get('name', '')} {email}".lower()
        if q in blob:
            out.append(rec)
    if not out:
        return "No contacts matched."
    lines = []
    for h in out[:20]:
        lines.append(
            f"- {h.get('name') or '?'} | {h.get('email') or ''} | "
            f"{h.get('phone') or ''} | {h.get('role_folder')}"
        )
    return "\n".join(lines)


def corpus_dict(collection, bm25, persons, suppress) -> dict:
    report = {}
    if config.LAST_INGEST_REPORT.is_file():
        try:
            report = json.loads(config.LAST_INGEST_REPORT.read_text(encoding="utf-8"))
        except Exception:
            pass
    stats = persons.get("stats") or {}
    folders = ", ".join(f.name for f in discover_role_folders())
    mem = memory.stats()
    return {
        "chunks": collection.count(),
        "bm25": len(bm25.ids),
        "people": stats.get("people"),
        "with_email": stats.get("with_email"),
        "suppress": suppress.get("count"),
        "last_ingest": report.get("finished_at") or "n/a",
        "folders": folders,
        "decisions": f"{mem['decisions']} on {mem['people_decided']} people",
        "notes": mem["notes"],
    }


def build_local_services(embedder, bm25, reranker, collection) -> list[ui.ServiceStatus]:
    return [
        ui.ServiceStatus(
            "Embeddings",
            "ok" if embedder.backend.startswith("sentence") else "warn",
            f"{embedder.backend} · dim={embedder._dim}",
        ),
        ui.ServiceStatus(
            "Chroma index",
            "ok" if collection.count() > 0 else "err",
            f"{collection.count()} chunks",
        ),
        ui.ServiceStatus("BM25", "ok" if bm25.ids else "warn", f"{len(bm25.ids)} docs"),
        ui.ServiceStatus(
            "Re-ranker",
            "ok" if "cross_encoder" in reranker.backend else "warn",
            reranker.backend,
        ),
    ]


def validate_emails_in_answer(answer: str, items: list[dict]) -> list[str]:
    ctx_emails = set()
    for it in items:
        e = ((it.get("metadata") or {}).get("email") or "").lower()
        if e:
            ctx_emails.add(e)
        for m in re.findall(
            r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", (it.get("document") or ""), re.I
        ):
            ctx_emails.add(m.lower())
    found = re.findall(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", answer, re.I)
    return [e for e in found if e.lower() not in ctx_emails]


def attach_person_cards(items: list[dict], persons: dict) -> str:
    cards = []
    seen = set()
    for it in items:
        pid = (it.get("metadata") or {}).get("person_id")
        if pid and pid not in seen:
            seen.add(pid)
            p = (persons.get("persons") or {}).get(pid)
            if p:
                role = (it.get("metadata") or {}).get("context_role") or ""
                prefix = f"[{role}] " if role else ""
                cards.append(prefix + format_person_card(p))
    if not cards:
        return ""
    return "PERSON CARDS:\n" + "\n".join(cards) + "\n\n"


def show_status(
    collection, embedder, bm25, reranker, persons, suppress, ping_remote: bool = True
) -> None:
    services = build_local_services(embedder, bm25, reranker, collection)
    if ping_remote:
        with ui.phase_status("Checking remote chat APIs…"):
            services = services + ui.check_remote_services()
    else:
        services.append(
            ui.ServiceStatus(
                "OpenRouter",
                "ok" if config.OPENROUTER_API_KEY else "err",
                "key set" if config.OPENROUTER_API_KEY else "missing key",
            )
        )
        services.append(
            ui.ServiceStatus(
                "Gemini",
                "ok" if config.GOOGLE_API_KEY else "err",
                "key set" if config.GOOGLE_API_KEY else "missing key",
            )
        )
        services.append(
            ui.ServiceStatus(
                "Ollama Cloud",
                "ok" if config.OLLAMA_API_KEY else "warn",
                "key set" if config.OLLAMA_API_KEY else "no key",
            )
        )
    ui.services_panel(services, corpus_dict(collection, bm25, persons, suppress))


def export_answer(question: str, answer: str, citations: list[str], fmt: str = "md") -> str:
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", (question or "answer").lower())[:40].strip("_")
    if fmt == "csv":
        import csv as _csv

        path = config.EXPORT_DIR / f"{ts}_{slug}.csv"
        # One row per shortlist entry when the answer is structured, else one row.
        rows = []
        for m in re.finditer(
            r"^#{2,3}\s*\d*\.?\s*(.+?)\s*[—–-]\s*(ADVANCE|HOLD|PASS)\b(.*?)(?=^#{2,3}|\Z)",
            answer,
            re.M | re.S,
        ):
            rows.append(
                {
                    "name": m.group(1).strip(),
                    "verdict": m.group(2),
                    "detail": " ".join(m.group(3).split())[:800],
                }
            )
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            if rows:
                w = _csv.DictWriter(f, fieldnames=["name", "verdict", "detail"])
                w.writeheader()
                w.writerows(rows)
            else:
                w = _csv.writer(f)
                w.writerow(["question", "answer"])
                w.writerow([question, answer])
        return str(path)

    path = config.EXPORT_DIR / f"{ts}_{slug}.md"
    body = [f"# {question}", "", f"*Generated {datetime.now().isoformat(timespec='seconds')}*", "", answer]
    if citations:
        body += ["", "## Sources", ""] + [f"- {c}" for c in citations]
    path.write_text("\n".join(body), encoding="utf-8")
    return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resume RAG chat — candid all-round recruiter")
    parser.add_argument("--role", default="")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--question", "-q", default="")
    parser.add_argument("--mode", default="search", choices=sorted(MODES))
    parser.add_argument("--mandate", default="", help="Mandate id to evaluate against")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-color", action="store_true", help="Disable Rich UI")
    parser.add_argument("--no-stream", action="store_true", help="Disable token streaming")
    parser.add_argument("--skip-ping", action="store_true", help="Skip remote API health checks")
    args = parser.parse_args(argv)

    ui.force_utf8_stdio()
    if args.no_color:
        ui.HAS_RICH = False  # type: ignore

    if not config.CHROMA_DIR.exists():
        ui.print_error("No index found. Run:\n  python -m resume_rag.ingest --reset")
        return 1

    ui.banner()

    with ui.phase_status(f"Loading embedder ({config.ST_EMBED_MODEL})…"):
        embedder = Embedder()
        embedder.setup()

    with ui.phase_status("Opening vector index (Chroma)…"):
        collection = get_collection(reset=False)

    with ui.phase_status("Loading BM25 hybrid index…"):
        bm25 = BM25Index()
        if not bm25.load():
            ui.print_system("BM25 missing — rebuilding from collection…", "warn")
            from .ingest import rebuild_bm25_from_collection

            bm25 = rebuild_bm25_from_collection(collection)

    reranker = Reranker()
    if args.no_rerank:
        config.USE_CROSS_ENCODER = False  # type: ignore
    # Deferred: the cross-encoder costs seconds and is only needed on first query.
    reranker.setup(lazy=True)

    with ui.phase_status("Loading contacts, persons, suppress list…"):
        contacts = load_contacts()
        persons = load_persons()
        suppress = load_suppress()

    role_filter = args.role.strip() or None
    if role_filter:
        role_filter, note = resolve_role_folder(role_filter, bm25.role_folders)
        if note:
            ui.print_system(note, "warn")
    mode = args.mode
    active_mandate = M.resolve(args.mandate) if args.mandate else None
    stream_enabled = not args.no_stream

    # Conversation state: keeps follow-ups ("what about his logistics?") resolvable.
    turns: list[tuple[str, str]] = []
    last_people: list[dict] = []
    last_answer = {"question": "", "answer": "", "citations": []}

    ui.set_completions(
        [p.get("name") or "" for p in (persons.get("persons") or {}).values() if p.get("name")][:400]
    )

    show_status(
        collection,
        embedder,
        bm25,
        reranker,
        persons,
        suppress,
        ping_remote=not args.skip_ping and not args.question,
    )
    ui.session_bar(mode, role_filter)
    if active_mandate:
        ui.print_ok(f"Mandate active: {active_mandate['title']} ({active_mandate['mandate_id']})")
    ui.print_system(
        "All-round candid recruiter. Fit questions → verdict YES/NO/MAYBE. "
        "Type /help · /mode candid · /decide · /export\n"
    )

    def resolve_person_arg(text: str) -> dict | None:
        """Resolve a name from a command argument, falling back to last context."""
        text = (text or "").strip().strip('"').strip("'")
        if not text:
            return last_people[0] if last_people else None
        hits = search_persons(persons, text, limit=1)
        return hits[0] if hits else None

    def split_person_and_rest(arg: str) -> tuple[dict | None, str]:
        """Split '<name> <rest>' where the name may contain spaces.

        Quoted names win; otherwise try the longest leading token run that still
        resolves to a person, so `/note Ruchit Thakuria prefers Pune` does not
        record the surname as part of the note.
        """
        arg = (arg or "").strip()
        if not arg:
            return (last_people[0] if last_people else None), ""
        m = re.match(r'^\s*["\'](.+?)["\']\s*(.*)$', arg, re.S)
        if m:
            return resolve_person_arg(m.group(1)), m.group(2).strip()

        tokens = arg.split()
        for n in range(min(5, len(tokens)), 0, -1):
            cand = " ".join(tokens[:n])
            hits = search_persons(persons, cand, limit=1)
            if hits and _name_matches(hits[0], cand):
                return hits[0], " ".join(tokens[n:]).strip()
        # Fall back to a single-token lookup so the caller can report a clean error.
        hits = search_persons(persons, tokens[0], limit=1)
        return (hits[0] if hits else None), " ".join(tokens[1:]).strip()

    def _name_matches(person: dict, text: str) -> bool:
        """Guard the greedy split: every word typed must appear in the name."""
        name = re.sub(r"[^a-z0-9 ]+", " ", (person.get("name") or "").lower())
        words = [w for w in re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split() if w]
        return bool(words) and all(w in name.split() for w in words)

    def ask(question: str, force_mode: str | None = None) -> None:
        nonlocal mode, role_filter, persons, contacts, suppress, last_people, turns

        m = force_mode or detect_mode(question, mode)
        t0 = time.perf_counter()
        timers = ui.PipelineTimers(mode=m, role=role_filter or "ALL")
        ui.print_user_question(question, m, role_filter)

        if m == "coverage":
            ui.print_coverage(coverage_report(persons, role_filter))
            return
        if m == "contact":
            q = re.sub(
                r"(?i)\b(email for|contact for|phone for|find contact|how do i reach|contact)\b",
                " ",
                question,
            ).strip(" ?:")
            ui.print_contacts(contacts_lookup(q or question, contacts, persons))
            return

        primary_people = resolve_people_from_question(question, persons, limit=3)
        # Follow-up with a pronoun and no new name: reuse the people last discussed.
        if not primary_people and last_people and re.search(
            r"(?i)\b(he|she|they|him|her|them|his|their|this (guy|person|candidate)|that one)\b",
            question,
        ):
            primary_people = last_people
            ui.print_system(
                f"context: {', '.join(p.get('name') or '?' for p in primary_people)}", "muted"
            )
        primary_ids = [p["person_id"] for p in primary_people if p.get("person_id")]

        items: list[dict] = []
        answer = ""
        model = ""
        try:
            with ui.multi_phase() as ctl:
                ctl["set"]("Hybrid retrieve (BM25 + vectors)…")
                t_r0 = time.perf_counter()

                if m == "compare":
                    parts = re.split(r"\s+vs\s+|\s+versus\s+|compare\s+", question, flags=re.I)
                    names = [p.strip() for p in parts if p.strip()]
                    pids = list(primary_ids)
                    for name in names[:4]:
                        hits = search_persons(persons, name, role_filter=role_filter, limit=2)
                        for h in hits:
                            if h.get("person_id") and h["person_id"] not in pids:
                                pids.append(h["person_id"])
                                primary_people.append(h)
                    if pids:
                        ctl["set"]("Packing locked evidence for compare…")
                        items = pack_people_evidence(
                            collection, embedder, bm25, reranker, pids[:4], question,
                            chunks_per_person=3,
                        )
                        for it in items:
                            meta = dict(it.get("metadata") or {})
                            meta["context_role"] = "PRIMARY"
                            it["metadata"] = meta
                    else:
                        items = retrieve_pipeline(
                            collection, embedder, bm25, reranker, question,
                            role_filter=role_filter, top_k=args.top_k, suppress=suppress,
                        )
                elif primary_ids and m in {"candid", "search"}:
                    ctl["set"](
                        f"Person-lock: {', '.join(p.get('name') or p['person_id'] for p in primary_people)}…"
                    )
                    items = retrieve_person_first(
                        collection, embedder, bm25, reranker, question, primary_ids,
                        role_filter=role_filter, top_k=max(args.top_k, 8), suppress=suppress,
                        primary_chunks=4, alt_slots=4 if m == "candid" else 2,
                    )
                else:
                    items = retrieve_pipeline(
                        collection, embedder, bm25, reranker, question,
                        role_filter=role_filter,
                        top_k=args.top_k if m != "shortlist" else max(args.top_k, 8),
                        suppress=suppress,
                        max_per_person=1 if m in {"shortlist", "candid"} else config.MAX_CHUNKS_PER_PERSON,
                    )

                timers.retrieve_s = time.perf_counter() - t_r0

                context, citations = items_to_context(items)
                if not context.strip():
                    ui.print_error("No relevant chunks found. Try /reindex or /role all")
                    return

                cards = attach_person_cards(items, persons)
                if cards:
                    context = cards + "EVIDENCE CHUNKS:\n" + context

                hist = {
                    p["person_id"]: memory.summarize_history(
                        p["person_id"], (active_mandate or {}).get("mandate_id")
                    )
                    for p in primary_people
                    if p.get("person_id")
                }
                hist = {k: v for k, v in hist.items() if v}
                convo = "\n".join(f"{q}\n-> {a[:300]}" for q, a in turns[-3:])

                sys_p, user = build_prompt(
                    m, question, context, role_filter,
                    primary_people=primary_people or None,
                    mandate=active_mandate,
                    history=hist,
                    conversation=convo,
                )
                ctl["set"]("Calling LLM (OpenRouter → Gemini → Ollama)…")

            t_l0 = time.perf_counter()
            if stream_enabled:
                try:
                    with ui.StreamRenderer(m) as sr:
                        for kind, payload in stream_with_failover(sys_p, user):
                            if kind == "token":
                                sr.feed(payload)
                            else:
                                model = payload
                        answer = sr.text
                except Exception as exc:
                    ui.print_system(f"stream failed ({exc}); falling back to blocking call", "warn")
                    answer, model = chat_with_failover(sys_p, user)
            else:
                answer, model = chat_with_failover(sys_p, user)

            timers.llm_s = time.perf_counter() - t_l0
            timers.model = model
            timers.sources_n = len(citations)
            timers.total_s = time.perf_counter() - t0

        except Exception as exc:
            ui.print_error(f"Pipeline failed: {exc}")
            if items:
                _, citations = items_to_context(items)
                ui.print_info_panel(
                    "Sources (raw)", "\n".join(f"• {c}" for c in citations), border="yellow"
                )
            return

        warnings = []
        bad = validate_emails_in_answer(answer, items)
        if bad:
            warnings.append(
                "Possible hallucinated emails (not in retrieved context): " + ", ".join(bad)
            )
        if primary_people and m == "candid":
            warnings.append(
                "Primary lock: "
                + ", ".join(p.get("name") or p.get("person_id") for p in primary_people)
            )

        ui.print_assistant_answer(
            answer, model=model, mode=m, citations=citations, warnings=warnings, timers=timers
        )

        last_people = primary_people or last_people
        turns.append((question, answer))
        del turns[:-MAX_TURNS]
        last_answer.update({"question": question, "answer": answer, "citations": citations})

    if args.question:
        force = args.mode if args.mode != "search" else None
        ask(args.question, force_mode=force)
        return 0
    if mode == "coverage" and not args.question:
        ui.print_coverage(coverage_report(persons, role_filter))
        return 0

    while True:
        try:
            line = ui.read_line(mode, role_filter)
        except (EOFError, KeyboardInterrupt):
            ui.goodbye()
            break
        if not line:
            continue
        low = line.lower()

        if low in {"/exit", "/quit", "exit", "quit"}:
            ui.goodbye()
            break
        if low in {"/help", "help"}:
            ui.print_help(HELP)
            continue
        if low == "/clear":
            turns.clear()
            last_people = []
            ui.print_ok("Conversation context cleared")
            continue
        if low == "/status":
            show_status(collection, embedder, bm25, reranker, persons, suppress, ping_remote=True)
            ui.session_bar(mode, role_filter)
            continue
        if low == "/coverage":
            ui.print_coverage(coverage_report(persons, role_filter))
            continue
        if low == "/roles":
            names = "\n".join(f"• {f.name}" for f in discover_role_folders())
            ui.print_info_panel("Role folders", names or "(none)", border="blue")
            continue
        if low == "/mandates":
            recs = M.list_all()
            if not recs:
                ui.print_system("No saved mandates. Create one with the agent tools or mandate_upsert.")
            else:
                body = "\n".join(
                    f"• {r['mandate_id']} — {r['title']}"
                    f"{' [' + r['role_folder'] + ']' if r.get('role_folder') else ''}"
                    f" ({r.get('status')})"
                    for r in recs
                )
                ui.print_info_panel("Mandates", body, border="blue")
            continue
        if low.startswith("/mandate"):
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                ui.print_system(
                    f"Active mandate: {active_mandate['mandate_id'] if active_mandate else 'none'}"
                )
            elif parts[1].strip().lower() in {"none", "off", "clear"}:
                active_mandate = None
                ui.print_ok("Mandate cleared")
            else:
                rec = M.resolve(parts[1].strip())
                if rec:
                    active_mandate = rec
                    ui.print_ok(f"Mandate → {rec['title']} ({rec['mandate_id']})")
                else:
                    ui.print_error(f"No mandate matching '{parts[1].strip()}' — try /mandates")
            continue
        if low.startswith("/role"):
            parts = line.split(maxsplit=1)
            if len(parts) == 1 or parts[1].strip().lower() in {"all", "*"}:
                role_filter = None
                ui.print_ok("Role filter cleared → ALL")
            else:
                resolved, note = resolve_role_folder(parts[1].strip(), bm25.role_folders)
                role_filter = resolved
                ui.print_ok(f"Role filter → {resolved or 'ALL'}" + (f"  ({note})" if note else ""))
            ui.session_bar(mode, role_filter)
            continue
        if low.startswith("/mode"):
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                ui.print_system(f"Current mode: {mode}")
            else:
                mm = parts[1].strip().lower()
                if mm in MODES:
                    mode = mm
                    ui.print_ok(f"Mode → {mode}")
                    ui.session_bar(mode, role_filter)
                else:
                    ui.print_error(
                        "Unknown mode. Use: search | candid | shortlist | contact | compare | coverage"
                    )
            continue
        if low.startswith("/contacts"):
            parts = line.split(maxsplit=1)
            ui.print_contacts(
                contacts_lookup(parts[1] if len(parts) > 1 else "", contacts, persons)
            )
            continue

        # --- memory commands ---
        if low.startswith("/decide"):
            arg = line[len("/decide") :].strip()
            # The verdict token marks the boundary, so names may contain spaces.
            tokens = arg.split()
            vpos = next(
                (i for i, t in enumerate(tokens) if t.upper().strip(",.") in memory.VERDICTS), -1
            )
            if vpos < 1:
                ui.print_error(
                    "Usage: /decide <name> <ADVANCE|HOLD|PASS|YES|NO|MAYBE> [reason]\n"
                    "e.g.  /decide Ruchit Thakuria ADVANCE strong greenfield evidence"
                )
                continue
            p = resolve_person_arg(" ".join(tokens[:vpos]))
            if not p:
                ui.print_error(f"No person matching '{' '.join(tokens[:vpos])}'")
                continue
            try:
                row = memory.record_decision(
                    person_id=p["person_id"],
                    person_name=p.get("name") or "",
                    verdict=tokens[vpos],
                    reason=" ".join(tokens[vpos + 1 :]),
                    mandate_id=(active_mandate or {}).get("mandate_id", ""),
                    actor="human",
                )
                ui.print_ok(
                    f"{row['verdict']} recorded for {p.get('name')}"
                    + (f" (mandate {row['mandate_id']})" if row.get("mandate_id") else "")
                )
            except ValueError as exc:
                ui.print_error(str(exc))
            continue
        if low.startswith("/note"):
            p, text = split_person_and_rest(line[len("/note") :])
            if not p or not text:
                ui.print_error('Usage: /note <name> <text>   (quote the name if ambiguous)')
                continue
            memory.record_note(
                person_id=p["person_id"], person_name=p.get("name") or "", text=text, actor="human"
            )
            ui.print_ok(f"Note saved for {p.get('name')}: {text[:60]}")
            continue
        if low.startswith("/history"):
            p, _ = split_person_and_rest(line[len("/history") :])
            if not p:
                ui.print_error("Usage: /history <name>")
                continue
            h = memory.history_for(p["person_id"], (active_mandate or {}).get("mandate_id"))
            lines = [f"{p.get('name')} — {h['decision_count']} decision(s)"]
            for d in h["decisions"]:
                lines.append(f"  [{d['ts']}] {d['verdict']} ({d.get('actor')}) {d.get('reason','')}")
            for n in h["notes"]:
                lines.append(f"  note [{n['ts']}] {n['text']}")
            ui.print_info_panel("History", "\n".join(lines), border="green")
            continue

        # --- explain ---
        if low.startswith("/why"):
            p, _ = split_person_and_rest(line[len("/why") :])
            if not p:
                ui.print_error("Usage: /why <name>   (after a search)")
                continue
            q = last_answer["question"] or (turns[-1][0] if turns else "")
            if not q:
                ui.print_error("Ask something first — /why explains the last query's ranking.")
                continue
            from agent_resume.api import resume_explain

            try:
                ex = resume_explain(q, p.get("name") or p["person_id"], role=role_filter)
            except Exception as exc:
                ui.print_error(f"explain failed: {exc}")
                continue
            if not ex.get("ok"):
                ui.print_error(str(ex.get("error")))
                continue
            rows = [f"query: {q}", f"person: {ex['person']}", ""]
            if not ex["in_candidate_pool"]:
                rows.append("NOT in the candidate pool for this query — neither arm retrieved them.")
            for c in ex["chunks"][:6]:
                rows.append(
                    f"  {c['filename'][:34]:34} dense={c['dense_rank']} bm25={c['bm25_rank']} "
                    f"fused={c['fused_rank']} rerank={c['rerank_rank']} arms={','.join(c['matched_arms'] or [])}"
                )
            ui.print_info_panel("Why this ranking", "\n".join(rows), border="magenta")
            continue

        # --- export ---
        if low.startswith("/export"):
            if not last_answer["answer"]:
                ui.print_error("Nothing to export yet.")
                continue
            parts = line.split(maxsplit=1)
            fmt = (parts[1].strip().lower() if len(parts) > 1 else "md")
            if fmt not in {"md", "csv"}:
                ui.print_error("Usage: /export md|csv")
                continue
            try:
                path = export_answer(
                    last_answer["question"], last_answer["answer"], last_answer["citations"], fmt
                )
                ui.print_ok(f"Exported → {path}")
            except Exception as exc:
                ui.print_error(f"Export failed: {exc}")
            continue

        if low == "/reindex":
            with ui.phase_status("Running incremental ingest…"):
                rc = subprocess.call(
                    [sys.executable, "-m", "resume_rag.ingest"], cwd=str(config.RESUMES_ROOT)
                )
            if rc == 0:
                ui.print_ok("Ingest finished")
            else:
                ui.print_error(f"Ingest exit code {rc}")
            bm25.load()
            persons = load_persons()
            contacts = load_contacts()
            suppress = load_suppress()
            show_status(collection, embedder, bm25, reranker, persons, suppress, ping_remote=False)
            continue
        if low == "/eval":
            with ui.phase_status("Running eval suite…"):
                rc = subprocess.call(
                    [sys.executable, "-m", "resume_rag.eval_run"], cwd=str(config.RESUMES_ROOT)
                )
            ui.print_system(f"Eval finished (exit {rc})", "ok" if rc == 0 else "warn")
            continue

        ask(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
