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
            collection,
            embedder,
            bm25,
            reranker,
            case["query"],
            top_k=case["expectations"]["top_k"],
        )
        names: set[str] = set()
        for r in results:
            for key in ("candidate_name", "name"):
                val = r.get(key)
                if val:
                    names.add(str(val))
            meta = r.get("metadata") or r.get("meta") or {}
            if isinstance(meta, dict):
                for key in ("candidate_name", "name"):
                    val = meta.get(key)
                    if val:
                        names.add(str(val))
        names_l = {n.lower() for n in names}
        expected = set(case["expectations"]["expected_names"])
        expected_l = {n.lower() for n in expected}
        assert expected_l & names_l, (
            f"case {case['id']!r}: expected one of {expected} in top-"
            f"{case['expectations']['top_k']} results, got {names}"
        )
