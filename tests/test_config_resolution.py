import pytest

from resume_rag import config


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch, tmp_path):
    monkeypatch.delenv("RESUME_CORPUS", raising=False)
    monkeypatch.delenv("RESUME_RAG_HOME", raising=False)
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home" / ".modern-recruiter"))
    yield
    config.configure(corpus_root=None)  # reset shared module state after every test


def test_cli_flag_wins_over_everything(monkeypatch, tmp_path):
    monkeypatch.setenv("RESUME_CORPUS", str(tmp_path / "env_corpus"))
    cli_dir = tmp_path / "cli_corpus"
    cli_dir.mkdir()
    result = config.resolve_corpus_root(cli_arg=str(cli_dir))
    assert result == cli_dir.resolve()


def test_env_var_wins_over_saved_config(monkeypatch, tmp_path):
    from resume_rag import user_config

    saved_dir = tmp_path / "saved_corpus"
    saved_dir.mkdir()
    user_config.save({"corpus_path": str(saved_dir)})

    env_dir = tmp_path / "env_corpus"
    env_dir.mkdir()
    monkeypatch.setenv("RESUME_CORPUS", str(env_dir))

    assert config.resolve_corpus_root() == env_dir.resolve()


def test_saved_config_used_when_no_flag_or_env(tmp_path):
    from resume_rag import user_config

    saved_dir = tmp_path / "saved_corpus"
    saved_dir.mkdir()
    user_config.save({"corpus_path": str(saved_dir)})

    assert config.resolve_corpus_root() == saved_dir.resolve()


def test_returns_none_when_nothing_resolves():
    assert config.resolve_corpus_root() is None


def test_configure_sets_rag_home_inside_corpus(tmp_path):
    corpus = tmp_path / "my_resumes"
    corpus.mkdir()
    config.configure(corpus_root=corpus)
    assert config.RESUMES_ROOT == corpus.resolve()
    assert config.RAG_HOME == corpus.resolve() / ".modern-recruiter"
    assert config.CHROMA_DIR == config.RAG_HOME / "chroma"
    assert config.EXPORT_DIR == config.RAG_HOME / "exports"
    assert config.LOCAL_BLOCKLIST_PATH == config.RAG_HOME / "local_blocklist.txt"


def test_configure_with_no_corpus_leaves_paths_none():
    config.configure(corpus_root=None)
    assert config.RESUMES_ROOT is None
    assert config.RAG_HOME is None
    assert config.CHROMA_DIR is None


def test_require_corpus_root_raises_when_unset():
    config.configure(corpus_root=None)
    with pytest.raises(RuntimeError, match="no corpus"):
        config.require_corpus_root()


def test_require_corpus_root_returns_path_when_set(tmp_path):
    corpus = tmp_path / "resumes"
    corpus.mkdir()
    config.configure(corpus_root=corpus)
    assert config.require_corpus_root() == corpus.resolve()


def test_resume_rag_home_env_overrides_derived_home(monkeypatch, tmp_path):
    corpus = tmp_path / "resumes"
    corpus.mkdir()
    forced = tmp_path / "custom_rag_home"
    monkeypatch.setenv("RESUME_RAG_HOME", str(forced))
    config.configure(corpus_root=corpus)
    assert config.RAG_HOME == forced
