import pytest


@pytest.fixture(autouse=True)
def isolated_corpus(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RESUME_CORPUS", raising=False)
    from resume_rag import config

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    config.configure(corpus_root=corpus)
    yield corpus
    config.configure(corpus_root=None)


def test_load_suppress_does_not_reference_outreach_dir():
    from resume_rag import config

    assert not hasattr(config, "OUTREACH_DIR")
    assert not hasattr(config, "BLOCKLIST_FILE")


def test_load_suppress_works_with_no_blocklist_file():
    from resume_rag.suppress import load_suppress

    result = load_suppress()
    assert result.get("count", 0) == 0


def test_load_suppress_reads_local_blocklist(isolated_corpus):
    from resume_rag import config
    from resume_rag.suppress import load_suppress

    config.RAG_HOME.mkdir(parents=True, exist_ok=True)
    config.LOCAL_BLOCKLIST_PATH.write_text("blocked@example.com\n", encoding="utf-8")
    result = load_suppress()
    assert result.get("count", 0) >= 1
