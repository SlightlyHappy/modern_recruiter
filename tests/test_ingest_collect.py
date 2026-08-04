from resume_rag.ingest import collect_docs


def test_collect_docs_routes_mislabeled_docx_by_content(tmp_path):
    role = tmp_path / "Sales"
    role.mkdir()
    fake = role / "resume.pdf"  # named .pdf, actually a docx zip
    fake.write_bytes(b"PK\x03\x04" + b"\x00" * 40)

    docs = collect_docs([role])
    assert len(docs) == 1
    path, folder_name, kind = docs[0]
    assert path == fake
    assert folder_name == "Sales"
    assert kind == "docx"


def test_collect_docs_recurses_into_subfolders(tmp_path):
    role = tmp_path / "Ops"
    role.mkdir()
    nested = role / "batch_2026"
    nested.mkdir()
    (nested / "resume.pdf").write_bytes(b"%PDF-1.4 x")

    docs = collect_docs([role])
    assert len(docs) == 1
    assert docs[0][0].name == "resume.pdf"


def test_collect_docs_skips_interview_and_template_txt(tmp_path):
    role = tmp_path / "Product"
    role.mkdir()
    (role / "interview_notes.txt").write_text("skip me", encoding="utf-8")
    (role / "cover_template.txt").write_text("skip me too", encoding="utf-8")
    (role / "resume.txt").write_text("Jane Doe, Product Manager", encoding="utf-8")

    docs = collect_docs([role])
    names = {p.name for p, _f, _k in docs}
    assert names == {"resume.txt"}


def test_collect_docs_skips_unknown_binary_files(tmp_path):
    role = tmp_path / "Finance"
    role.mkdir()
    (role / "notes.bin").write_bytes(b"\x01\x02\x03\x04")

    docs = collect_docs([role])
    assert docs == []
