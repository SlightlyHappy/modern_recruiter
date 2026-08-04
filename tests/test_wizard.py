import pytest


def test_validate_corpus_path_rejects_missing_dir(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    ok, msg = validate_corpus_path(str(tmp_path / "does_not_exist"))
    assert ok is False
    assert "not exist" in msg.lower()


def test_validate_corpus_path_rejects_file(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    f = tmp_path / "a_file.txt"
    f.write_text("x")
    ok, msg = validate_corpus_path(str(f))
    assert ok is False
    assert "not a folder" in msg.lower() or "directory" in msg.lower()


def test_validate_corpus_path_warns_on_empty_dir_but_accepts(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    d = tmp_path / "empty_corpus"
    d.mkdir()
    ok, msg = validate_corpus_path(str(d))
    assert ok is True
    assert "empty" in msg.lower() or "no documents" in msg.lower()


def test_validate_corpus_path_accepts_dir_with_files(tmp_path):
    from agent_resume.wizard import validate_corpus_path

    d = tmp_path / "corpus"
    d.mkdir()
    (d / "resume.pdf").write_bytes(b"%PDF-1.4 fake")
    ok, msg = validate_corpus_path(str(d))
    assert ok is True


def test_detect_hardware_returns_expected_shape():
    from agent_resume.wizard import detect_hardware

    result = detect_hardware()
    assert "cuda_available" in result
    assert isinstance(result["cuda_available"], bool)


def test_run_interactive_writes_global_config(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    corpus = tmp_path / "resumes"
    corpus.mkdir()

    from agent_resume import wizard

    # 5 provider-key prompts (all skipped) + local-Ollama y/n (skipped) + corpus path + ingest-now n
    answers = ["", "", "", "", "", "n", str(corpus), "n"]
    wizard.run_interactive(stdin_lines=answers)

    from resume_rag import user_config

    saved = user_config.load()
    assert saved.get("corpus_path") == str(corpus.resolve())


def test_run_interactive_records_provider_order_in_opt_in_order(monkeypatch, tmp_path):
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    corpus = tmp_path / "resumes"
    corpus.mkdir()

    from agent_resume import wizard

    # openrouter blank(skip), gemini="k1"(opt in), ollama_cloud blank(skip),
    # openai="k2"(opt in), anthropic blank(skip), local-ollama="y"(opt in),
    # corpus path, decline ingest.
    answers = ["", "k1", "", "k2", "", "y", str(corpus), "n"]
    result = wizard.run_interactive(stdin_lines=answers)

    assert result["provider_order"] == ["gemini", "openai", "ollama_local"]
    assert result["GOOGLE_API_KEY"] == "k1"
    assert result["OPENAI_API_KEY"] == "k2"
