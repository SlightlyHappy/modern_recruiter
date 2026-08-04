"""
Ingest resumes: local embeds, hybrid BM25, person cards, incremental + quality report.

Usage:
  python -m resume_rag.ingest
  python -m resume_rag.ingest --reset
  python -m resume_rag.ingest --folder "Head of Operations"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import config
from .extract import (
    chunk_text,
    discover_role_folders,
    extract_emails_phones,
    extract_pdf_text,
    extract_text_file,
    file_fingerprint,
    load_contacts_from_csvs,
)
from .features import extract as extract_features
from .hybrid import BM25Index
from .identity import normalize_email, person_id, resolve_name
from .persons import recompute_stats, save_persons, upsert_person
from .store import Embedder, delete_by_source_path, get_collection, upsert_chunks
from .suppress import is_suppressed, load_suppress, suppress_reason
from .taxonomy import tag_text

try:
    from . import ui as _ui
except Exception:
    _ui = None  # type: ignore


def log(msg: str = "") -> None:
    if _ui is not None and getattr(_ui, "HAS_RICH", False) and _ui.is_tty():
        _ui.print_system(msg)
    else:
        print(msg, flush=True)


def load_manifest() -> dict:
    if config.MANIFEST_PATH.is_file():
        try:
            return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"files": {}, "updated_at": None, "embed_backend": None}


def save_manifest(manifest: dict) -> None:
    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def collect_docs(folders: list[Path]) -> list[tuple[Path, str, str]]:
    from .extract import sniff_kind

    out: list[tuple[Path, str, str]] = []
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            low = path.name.lower()
            if low.startswith("interview_") or low.endswith("_template.txt"):
                continue
            kind = sniff_kind(path)
            if kind == "unknown":
                continue
            out.append((path, folder.name, kind))
    return out


def read_document(path: Path, kind: str) -> str:
    from .extract import extract_doc_text_best_effort, extract_docx_text

    if kind == "pdf":
        return extract_pdf_text(path)
    if kind == "docx":
        return extract_docx_text(path)
    if kind == "doc":
        return extract_doc_text_best_effort(path)
    return extract_text_file(path)


BATCH_GET = 2000


def iter_collection(collection, batch: int = BATCH_GET):
    """Page through the whole collection instead of materializing it at once."""
    total = collection.count()
    offset = 0
    while offset < total:
        data = collection.get(
            include=["documents", "metadatas"], limit=batch, offset=offset
        )
        ids = data.get("ids") or []
        if not ids:
            break
        yield ids, (data.get("documents") or []), (data.get("metadatas") or [])
        offset += len(ids)


def rebuild_bm25_from_collection(collection) -> BM25Index:
    """Rebuild sparse index from all chroma docs."""
    bm25 = BM25Index()
    try:
        if collection.count() == 0:
            bm25.build([], [], [])
            bm25.save()
            return bm25
        ids_all: list[str] = []
        docs_all: list[str] = []
        metas_all: list[dict] = []
        for ids, docs, metas in iter_collection(collection):
            ids_all.extend(ids)
            docs_all.extend(docs)
            metas_all.extend(metas)
        bm25.build(ids_all, docs_all, metas_all)
        bm25.save()
        log(f"BM25 rebuilt: {len(ids_all)} docs")
    except Exception as exc:
        log(f"BM25 rebuild warn: {exc}")
        bm25.build([], [], [])
    return bm25


def rebuild_persons_from_manifest_and_metas(
    collection,
    contacts: dict,
    suppress: dict,
) -> dict:
    from .persons import empty_store

    store = empty_store()
    try:
        # Features are computed per source document, not per chunk, so chunks are
        # regrouped by file before extraction.
        by_source: dict[str, list[tuple[int, str, dict]]] = {}
        for _ids, docs, metas in iter_collection(collection):
            for doc, meta in zip(docs, metas):
                meta = meta or {}
                key = meta.get("source_path") or meta.get("filename") or ""
                by_source.setdefault(key, []).append(
                    (int(meta.get("chunk_index") or 0), doc or "", meta)
                )

        for _key, rows in by_source.items():
            rows.sort(key=lambda r: r[0])
            meta = rows[0][2]
            full_text = "\n".join(r[1] for r in rows)
            pid = meta.get("person_id") or person_id(
                meta.get("email") or "",
                meta.get("phone") or "",
                meta.get("candidate_name") or "",
                meta.get("role_folder") or "",
            )
            email = meta.get("email") or ""
            tags = [t for t in (meta.get("tags") or "").split(",") if t]
            upsert_person(
                store,
                person_id=pid,
                name=meta.get("candidate_name") or "",
                email=email,
                phone=meta.get("phone") or "",
                role_folder=meta.get("role_folder") or "",
                filename=meta.get("filename") or "",
                source_path=meta.get("source_path") or "",
                tags=tags,
                snippet=(rows[0][1] or "")[:400],
                suppressed=is_suppressed(email, suppress),
                suppress_reasons=suppress_reason(email, suppress),
                features=extract_features(full_text),
            )
    except Exception as exc:
        log(f"persons rebuild warn: {exc}")
    stats = recompute_stats(store)
    store["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_persons(store)
    log(f"Persons: {stats.get('people')} (email={stats.get('with_email')})")
    return store


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(  # type: ignore[attr-defined]
            encoding="utf-8", errors="replace", line_buffering=True
        )
    except Exception:
        pass
    if _ui is not None:
        _ui.force_utf8_stdio()

    parser = argparse.ArgumentParser(description="Ingest resumes (hybrid-ready, incremental)")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--folder", action="append", default=[])
    parser.add_argument("--corpus", type=str, default=None, help="Resume corpus folder")
    args = parser.parse_args(argv)

    config.configure(corpus_root=args.corpus)
    root = config.require_corpus_root()
    folders = discover_role_folders(root)
    if args.folder:
        want = {f.lower() for f in args.folder}
        folders = [f for f in folders if f.name.lower() in want]

    log(f"Root: {root}")
    log(f"Role folders ({len(folders)}):")
    for f in folders:
        n_pdf = len(list(f.glob("*.pdf")))
        n_txt = len([t for t in f.glob("*.txt") if not t.name.lower().startswith("interview_")])
        log(f"  - {f.name}  ({n_pdf} pdf, {n_txt} txt)")

    contacts = load_contacts_from_csvs(root)
    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    config.CONTACTS_PATH.write_text(json.dumps(contacts, indent=2), encoding="utf-8")
    log(f"Contacts: {len(contacts['by_email'])} emails, {len(contacts['by_name'])} names")

    suppress = load_suppress()
    log(f"Suppress list: {suppress.get('count', 0)} emails (blocklist+sent logs)")

    log("Loading local embedder…")
    embedder = Embedder()
    backend = embedder.setup()
    log(f"Embedding backend: {backend}  dim={embedder._dim}")
    try:
        moved = embedder.cache.migrate_legacy_json()
        if moved:
            log(f"Migrated {moved} vectors from legacy JSON embed cache → sqlite")
    except Exception as exc:
        log(f"embed cache migration warn: {exc}")

    manifest = load_manifest()
    need_reset = args.reset
    prev_backend = manifest.get("embed_backend")
    if prev_backend and prev_backend != backend and not args.reset:
        log(f"Embed backend changed ({prev_backend} → {backend}); forcing full rebuild.")
        need_reset = True

    collection = get_collection(reset=need_reset)
    if need_reset:
        manifest = {"files": {}, "updated_at": None, "embed_backend": backend}
    else:
        manifest["embed_backend"] = backend

    before_files = set(manifest.get("files") or {})
    docs = collect_docs(folders)
    log(f"Total documents: {len(docs)}")
    log("Mode: " + ("FULL RESET" if need_reset else "INCREMENTAL"))

    indexed = skipped = empty = errors = updated = 0
    new_keys: list[str] = []
    total = len(docs)

    progress = _ui.make_ingest_progress() if _ui is not None else None
    task_id = None
    if progress is not None:
        progress.start()
        task_id = progress.add_task("Ingest", total=total)

    def _tick(n: int, desc: str) -> None:
        if progress is not None and task_id is not None:
            progress.update(task_id, completed=n, description=desc[:48])

    try:
        for n, (path, role, kind) in enumerate(docs, 1):
            fp = file_fingerprint(path)
            key = str(path.resolve())
            prev = (manifest.get("files") or {}).get(key)
            if prev and prev.get("fp") == fp and prev.get("status") == "ok" and not need_reset:
                skipped += 1
                _tick(n, f"skip {role}/{path.name}")
                if progress is None and (n % 50 == 0 or n == total):
                    log(f"  … {n}/{total} skipped_unchanged={skipped}")
                continue

            was_known = key in before_files
            try:
                text = read_document(path, kind)
            except Exception as exc:
                errors += 1
                log(f"  ERROR read {role}/{path.name}: {exc}")
                _tick(n, f"error {path.name}")
                continue

            if len(text) < config.MIN_TEXT_CHARS:
                if progress is None:
                    log(f"  EMPTY/SKIP ({kind}): {role}/{path.name}")
                empty += 1
                delete_by_source_path(collection, key)
                manifest.setdefault("files", {})[key] = {
                    "fp": fp,
                    "status": "empty",
                    "role": role,
                    "kind": kind,
                    "chunks": 0,
                }
                _tick(n, f"empty {path.name}")
                continue

            emails, phones = extract_emails_phones(text)
            email = normalize_email(emails[0]) if emails else ""
            phone = phones[0] if phones else ""
            csv_name = ""
            if email and email in contacts["by_email"]:
                rec = contacts["by_email"][email]
                csv_name = rec.get("name") or ""
                phone = phone or rec.get("phone") or ""
            from .identity import guess_name_from_text

            text_guess = guess_name_from_text(text)
            if not csv_name and text_guess and text_guess.lower() in contacts["by_name"]:
                rec = contacts["by_name"][text_guess.lower()]
                csv_name = rec.get("name") or text_guess
                email = email or normalize_email(rec.get("email") or "")
                phone = phone or rec.get("phone") or ""

            name = resolve_name(
                text_guess=text_guess,
                filename=path.name,
                csv_name=csv_name,
                email=email,
            )
            pid = person_id(email, phone, name, role)
            tags = tag_text(text)
            tags_str = ",".join(tags)
            suppressed = is_suppressed(email, suppress)
            s_reason = suppress_reason(email, suppress) if suppressed else ""

            chunks = chunk_text(text)
            delete_by_source_path(collection, key)

            ids: list[str] = []
            documents: list[str] = []
            metas: list[dict] = []
            for i, ch in enumerate(chunks):
                cid = f"{fp}_{i}"
                ids.append(cid)
                header = (
                    f"[Role folder: {role}]\n"
                    f"[File: {path.name}]\n"
                    f"[Candidate: {name}]\n"
                    f"[person_id: {pid}]\n"
                    f"[Email: {email or 'n/a'}] [Phone: {phone or 'n/a'}]\n"
                    f"[Tags: {tags_str}]\n\n"
                )
                documents.append(header + ch)
                metas.append(
                    {
                        "role_folder": role,
                        "filename": path.name,
                        "source_path": key,
                        "candidate_name": name,
                        "person_id": pid,
                        "email": email or "",
                        "phone": phone or "",
                        "chunk_index": i,
                        "kind": kind,
                        "tags": tags_str,
                        "suppressed": "1" if suppressed else "0",
                    }
                )

            try:
                embeddings = embedder.embed(documents)
                upsert_chunks(collection, ids, documents, metas, embeddings)
            except Exception as exc:
                errors += 1
                log(f"  ERROR embed/upsert {role}/{path.name}: {exc}")
                _tick(n, f"error {path.name}")
                continue

            if was_known:
                updated += 1
            else:
                indexed += 1
                new_keys.append(key)

            manifest.setdefault("files", {})[key] = {
                "fp": fp,
                "status": "ok",
                "role": role,
                "kind": kind,
                "chunks": len(chunks),
                "name": name,
                "email": email,
                "phone": phone,
                "person_id": pid,
                "tags": tags,
            }
            if progress is None:
                log(
                    f"  [{n}/{total}] INDEXED {role}/{path.name}  chunks={len(chunks)}  "
                    f"name={name}  email={email or '-'}  tags={tags_str or '-'}"
                )
            _tick(n, f"{role}/{path.name}")

            if (indexed + updated) % 10 == 0:
                save_manifest(manifest)
                embedder.flush_cache()
                if progress is None:
                    log(f"  … checkpoint (new={indexed} updated={updated} coll≈{collection.count()})")
    finally:
        if progress is not None:
            progress.stop()

    save_manifest(manifest)
    embedder.flush_cache()

    log("Rebuilding BM25 + person cards…")
    rebuild_bm25_from_collection(collection)
    person_store = rebuild_persons_from_manifest_and_metas(collection, contacts, suppress)

    report = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "reset" if need_reset else "incremental",
        "new_indexed": indexed,
        "updated": updated,
        "skipped_unchanged": skipped,
        "empty": empty,
        "errors": errors,
        "collection_count": collection.count(),
        "people": (person_store.get("stats") or {}).get("people"),
        "people_with_email": (person_store.get("stats") or {}).get("with_email"),
        "suppress_count": suppress.get("count"),
        "embed_backend": backend,
    }
    config.LAST_INGEST_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    empty_note = (
        f"empty: {empty}"
        + (
            f"  ({empty} file(s) had no extractable text — likely scanned images with no"
            " text layer; see last_ingest_report.json for the list)"
            if empty
            else ""
        )
    )
    summary = (
        f"new: {indexed}   updated: {updated}   skipped: {skipped}\n"
        f"{empty_note}   errors: {errors}\n"
        f"chunks: {report['collection_count']}   people: {report['people']}   "
        f"with_email: {report['people_with_email']}\n"
        f"suppress emails: {report['suppress_count']}\n"
        f"index: {config.CHROMA_DIR}\n"
        f"chat: modern-recruiter chat"
    )
    if _ui is not None and getattr(_ui, "HAS_RICH", False):
        _ui.print_info_panel("Ingest complete", summary, border="green" if errors == 0 else "yellow")
    else:
        log()
        log("=== Ingest delta / quality ===")
        log(summary)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
