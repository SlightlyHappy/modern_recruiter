from pathlib import Path

from resume_rag.extract import sniff_kind


def test_sniff_kind_pdf_by_content(tmp_path):
    f = tmp_path / "resume.pdf"
    f.write_bytes(b"%PDF-1.7\n%rest of a real pdf...")
    assert sniff_kind(f) == "pdf"


def test_sniff_kind_docx_mislabeled_as_pdf(tmp_path):
    # DOCX is a zip container: PK\x03\x04 magic bytes, regardless of extension.
    f = tmp_path / "resume.pdf"
    f.write_bytes(b"PK\x03\x04" + b"\x00" * 40)
    assert sniff_kind(f) == "docx"


def test_sniff_kind_legacy_doc_by_ole_header(tmp_path):
    f = tmp_path / "resume.pdf"
    f.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 40)
    assert sniff_kind(f) == "doc"


def test_sniff_kind_plain_text(tmp_path):
    f = tmp_path / "resume.txt"
    f.write_text("Jane Doe\nSoftware Engineer\n", encoding="utf-8")
    assert sniff_kind(f) == "txt"


def test_sniff_kind_unknown_binary(tmp_path):
    f = tmp_path / "mystery.bin"
    f.write_bytes(b"\x01\x02\x03\x04\x05\x06\x07\x08")
    assert sniff_kind(f) == "unknown"


def test_sniff_kind_empty_file(tmp_path):
    f = tmp_path / "empty.pdf"
    f.write_bytes(b"")
    assert sniff_kind(f) == "unknown"


def test_extract_docx_text_reads_paragraphs(tmp_path):
    from docx import Document  # python-docx

    from resume_rag.extract import extract_docx_text

    f = tmp_path / "resume.docx"
    doc = Document()
    doc.add_paragraph("Jane Doe")
    doc.add_paragraph("Senior Software Engineer, 8 years experience")
    doc.save(str(f))

    text = extract_docx_text(f)
    assert "Jane Doe" in text
    assert "Senior Software Engineer" in text


def test_extract_docx_text_reads_tables(tmp_path):
    from docx import Document

    from resume_rag.extract import extract_docx_text

    f = tmp_path / "resume_with_table.docx"
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skill"
    table.rows[0].cells[1].text = "Python"
    doc.save(str(f))

    text = extract_docx_text(f)
    assert "Python" in text


def test_extract_doc_text_best_effort_salvages_printable_runs(tmp_path):
    from resume_rag.extract import extract_doc_text_best_effort

    f = tmp_path / "legacy.doc"
    # Simulated legacy .doc: OLE header + binary noise + a run of real text
    # long enough to clear MIN_TEXT_CHARS, the way stray control bytes would
    # surround readable text in a real binary .doc stream.
    f.write_bytes(
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        + b"\x00\x01\x02\x03" * 10
        + b"Jane Doe Senior Software Engineer with eight years of experience in backend systems and distributed infrastructure."
        + b"\x00\x01\x02\x03" * 10
    )
    text = extract_doc_text_best_effort(f)
    assert "Jane Doe" in text
    assert "backend systems" in text


def test_extract_doc_text_best_effort_returns_empty_for_pure_noise(tmp_path):
    from resume_rag.extract import extract_doc_text_best_effort

    f = tmp_path / "corrupt.doc"
    f.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00\x01\x02\x03" * 20)
    text = extract_doc_text_best_effort(f)
    assert text == ""


def test_discover_role_folders_finds_pdf_subfolders(tmp_path):
    from resume_rag.extract import discover_role_folders

    role = tmp_path / "Engineering"
    role.mkdir()
    (role / "a.pdf").write_bytes(b"%PDF-1.4 x")
    result = discover_role_folders(tmp_path)
    assert role in result


def test_discover_role_folders_flat_layout_returns_root_itself(tmp_path):
    from resume_rag.extract import discover_role_folders

    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 x")
    (tmp_path / "b.docx").write_bytes(b"PK\x03\x04" + b"\x00" * 20)
    result = discover_role_folders(tmp_path)
    assert result == [tmp_path]


def test_discover_role_folders_empty_root_returns_nothing(tmp_path):
    from resume_rag.extract import discover_role_folders

    assert discover_role_folders(tmp_path) == []
