from unittest.mock import patch


def test_no_subcommand_prints_help_and_exits_nonzero(capsys):
    from agent_resume.main import main

    code = main([])
    assert code != 0
    captured = capsys.readouterr()
    assert "modern-recruiter" in captured.out + captured.err


def test_ingest_subcommand_dispatches_with_ensured_corpus(monkeypatch, tmp_path):
    from agent_resume import main as main_mod

    corpus = tmp_path / "resumes"
    corpus.mkdir()
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RESUME_CORPUS", str(corpus))

    called = {}

    def fake_ingest_main(argv):
        called["argv"] = argv
        return 0

    with patch.object(main_mod, "_ingest_main", fake_ingest_main):
        code = main_mod.main(["ingest", "--reset"])

    assert code == 0
    assert "--reset" in called["argv"]


def test_tools_subcommand_forwards_remaining_argv(monkeypatch, tmp_path):
    from agent_resume import main as main_mod

    corpus = tmp_path / "resumes"
    corpus.mkdir()
    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RESUME_CORPUS", str(corpus))

    called = {}

    def fake_cli_main(argv):
        called["argv"] = argv
        return 0

    with patch.object(main_mod, "_tools_main", fake_cli_main):
        code = main_mod.main(["tools", "status"])

    assert code == 0
    assert called["argv"] == ["status"]


def test_chat_triggers_wizard_when_no_corpus_resolvable(monkeypatch, tmp_path):
    from agent_resume import main as main_mod

    monkeypatch.setenv("MODERN_RECRUITER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RESUME_CORPUS", raising=False)

    wizard_called = {}

    def fake_wizard():
        wizard_called["ran"] = True
        corpus = tmp_path / "wizard_corpus"
        corpus.mkdir()
        from resume_rag import config

        config.configure(corpus_root=corpus)
        return {"corpus_path": str(corpus)}

    def fake_chat_main(argv):
        return 0

    with patch.object(main_mod, "_run_wizard", fake_wizard), patch.object(
        main_mod, "_chat_main", fake_chat_main
    ):
        code = main_mod.main(["chat"])

    assert code == 0
    assert wizard_called.get("ran") is True
