"""
Run frozen eval set against hybrid retrieval (no LLM required for most checks).

  python -m resume_rag.eval_run
"""

from __future__ import annotations

import json
import sys
from typing import Any

from . import config
from .hybrid import BM25Index
from .persons import coverage_report, load_persons, search_persons
from .rerank import Reranker
from .retrieve import retrieve_pipeline
from .store import Embedder, get_collection


def load_eval() -> list[dict]:
    return json.loads(config.EVAL_SET_PATH.read_text(encoding="utf-8"))


def pass_contact(case: dict, persons: dict) -> tuple[bool, str]:
    hits = search_persons(persons, case["q"], limit=10)
    blob = " ".join(
        json.dumps(h).lower() for h in hits
    )
    for sub in case.get("expect_email_substr") or []:
        if sub.lower() not in blob:
            return False, f"missing email substr {sub}"
    for sub in case.get("expect_name_substr") or []:
        if sub.lower() not in blob:
            return False, f"missing name substr {sub}"
    if not hits and not case.get("allow_weak"):
        return False, "no person hits"
    return True, f"hits={len(hits)}"


def pass_search(case: dict, items: list[dict]) -> tuple[bool, str]:
    if case.get("allow_weak"):
        return True, f"weak_ok pool={len(items)}"
    blob = " ".join(
        (
            (it.get("document") or "")
            + " "
            + json.dumps(it.get("metadata") or {})
        ).lower()
        for it in items
    )
    for sub in case.get("expect_name_substr") or []:
        if sub.lower() in blob:
            return True, f"name_hit:{sub}"
    for sub in case.get("expect_tag_or_text") or []:
        if sub.lower() in blob:
            return True, f"text_hit:{sub}"
    if case.get("expect_has_email"):
        if any((it.get("metadata") or {}).get("email") for it in items):
            return True, "has_email"
        return False, "no email in hits"
    min_hits = case.get("expect_min_hits")
    if min_hits and len(items) >= min_hits:
        return True, f"min_hits={len(items)}"
    if items and not (
        case.get("expect_name_substr")
        or case.get("expect_tag_or_text")
        or case.get("expect_has_email")
    ):
        return True, f"pool={len(items)}"
    if not items:
        return False, "empty retrieval"
    return False, "expected substr not in pool"


def main() -> int:
    if not config.EVAL_SET_PATH.is_file():
        print("No eval_set.json")
        return 1
    if not config.CHROMA_DIR.exists():
        print("No index — run ingest first")
        return 1

    print("Loading for eval…", flush=True)
    embedder = Embedder()
    embedder.setup()
    collection = get_collection(False)
    bm25 = BM25Index()
    if not bm25.load():
        from .ingest import rebuild_bm25_from_collection

        bm25 = rebuild_bm25_from_collection(collection)
    reranker = Reranker()
    reranker.setup()
    persons = load_persons()
    cases = load_eval()

    ok = 0
    fail = 0
    for case in cases:
        cid = case.get("id")
        typ = case.get("type")
        role = case.get("role")
        try:
            if typ == "coverage":
                rep = coverage_report(persons, None)
                people = (persons.get("stats") or {}).get("people") or 0
                min_p = case.get("expect_min_people") or 1
                good = people >= min_p
                detail = f"people={people}"
            elif typ == "contact":
                good, detail = pass_contact(case, persons)
            else:
                items = retrieve_pipeline(
                    collection,
                    embedder,
                    bm25,
                    reranker,
                    case["q"],
                    role_filter=role,
                    top_k=8,
                    suppress=None,
                    max_per_person=1 if typ == "shortlist" else 2,
                )
                good, detail = pass_search(case, items)
        except Exception as exc:
            good, detail = False, f"error:{exc}"

        status = "PASS" if good else "FAIL"
        if good:
            ok += 1
        else:
            fail += 1
        print(f"  [{status}] {cid} ({typ}) — {detail}", flush=True)

    total = ok + fail
    print(f"\nEval: {ok}/{total} passed, {fail} failed", flush=True)
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
