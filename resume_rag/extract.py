"""PDF text extraction + chunking + folder discovery."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

from . import config


def _has_resume_like_files(folder: Path) -> bool:
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".pdf", ".docx", ".doc", ".txt"}:
            return True
    return False


def discover_role_folders(root: Path | None = None) -> list[Path]:
    root = root or config.RESUMES_ROOT
    if root is None:
        return []
    folders: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if p.name in config.SKIP_DIRS or p.name.startswith("."):
            continue
        if _has_resume_like_files(p):
            folders.append(p)
    if folders:
        return folders
    # Flat layout: no qualifying subfolders, but the root itself has resumes
    # directly inside it. Treat the root as one implicit role folder instead
    # of silently returning zero results.
    if _has_resume_like_files(root):
        return [root]
    return []


def file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    h.update(str(path.resolve()).encode())
    h.update(str(path.stat().st_size).encode())
    h.update(str(path.stat().st_mtime_ns).encode())
    return h.hexdigest()[:24]


def sniff_kind(path: Path) -> str:
    """Identify a document's real type from its bytes, never its extension.

    Real-world resume corpora routinely have files with the wrong extension
    (a DOCX saved as "resume.pdf" is common). Extension is only used as a
    last-resort fallback for plain text, which has no reliable magic bytes.
    """
    try:
        with path.open("rb") as f:
            head = f.read(8)
    except Exception:
        return "unknown"

    if not head:
        return "unknown"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        return "docx"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "doc"

    # Plain text has no reliable magic; require mostly printable characters and
    # reject control-heavy binary blobs that still decode as UTF-8.
    def _looks_like_text(raw: bytes) -> bool:
        if not raw:
            return False
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                s = raw.decode("cp1252")
            except Exception:
                return False
        printable = sum(1 for ch in s if ch.isprintable() or ch in "\n\r\t")
        return printable / max(len(s), 1) >= 0.85

    if _looks_like_text(head):
        return "txt"
    return "unknown"


def extract_pdf_text(path: Path) -> str:
    try:
        import fitz

        doc = fitz.open(path)
        parts = [page.get_text("text") for page in doc]
        doc.close()
        text = "\n".join(parts).strip()
        if len(text) >= config.MIN_TEXT_CHARS:
            return _normalize(text)
    except Exception:
        pass
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        if len(text) >= config.MIN_TEXT_CHARS:
            return _normalize(text)
    except Exception:
        pass
    return ""


def extract_docx_text(path: Path) -> str:
    try:
        from docx import Document

        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text)
        text = "\n".join(parts).strip()
        if text:
            return _normalize(text)
    except Exception:
        pass
    return ""


def extract_doc_text_best_effort(path: Path) -> str:
    """Legacy binary .doc has no maintained pure-Python parser. Salvage runs of
    printable ASCII from the OLE byte stream — crude, but recovers enough for
    search on most real-world files. Genuinely corrupt/unreadable files return "".
    """
    try:
        raw = path.read_bytes()
    except Exception:
        return ""

    runs: list[str] = []
    current: list[str] = []
    for byte in raw:
        ch = chr(byte)
        if 32 <= byte < 127 or ch in "\n\t":
            current.append(ch)
        else:
            if len(current) >= 4:
                runs.append("".join(current))
            current = []
    if len(current) >= 4:
        runs.append("".join(current))

    text = "\n".join(r.strip() for r in runs if r.strip()).strip()
    text = re.sub(r"\s{2,}", " ", text)
    if len(text) >= config.MIN_TEXT_CHARS:
        return _normalize(text)
    return ""


def extract_text_file(path: Path) -> str:
    """Read plain-text resume exports (.txt)."""
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = path.read_text(encoding=enc)
            return _normalize(text)
        except Exception:
            continue
    return ""


def _normalize(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        # prefer break on paragraph/sentence
        if end < n:
            window = text[start:end]
            br = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(". "))
            if br > chunk_size * 0.4:
                end = start + br + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks


def load_contacts_from_csvs(root: Path | None = None) -> dict[str, dict]:
    """
    Load contacts from candidates_ats.csv / *applicants*.csv under role folders.
    Returns dict keyed by lowercase email and by normalized name.
    """
    root = root or config.RESUMES_ROOT
    by_email: dict[str, dict] = {}
    by_name: dict[str, dict] = {}

    csv_files = list(root.glob("**/*candidates_ats.csv"))
    csv_files += list(root.glob("**/*applicants*.csv"))
    csv_files += list(root.glob("*applicants*.csv"))

    seen_paths: set[Path] = set()
    for csv_path in csv_files:
        csv_path = csv_path.resolve()
        if csv_path in seen_paths:
            continue
        seen_paths.add(csv_path)
        try:
            with csv_path.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    name = (row.get("full_name") or row.get("Name") or "").strip()
                    email = (row.get("email") or row.get("Email") or row.get("regex_email") or "").strip().lower()
                    phone = (row.get("phone") or row.get("Phone") or row.get("regex_phone") or "").strip()
                    role_folder = csv_path.parent.name
                    rec = {
                        "name": name,
                        "email": email,
                        "phone": phone,
                        "role_folder": role_folder,
                        "csv": str(csv_path),
                        "title": (row.get("current_title") or row.get("Title") or "").strip(),
                        "company": (row.get("current_company") or row.get("Company") or "").strip(),
                    }
                    if email:
                        by_email[email] = rec
                    if name:
                        by_name[name.lower()] = rec
        except Exception:
            continue

    return {"by_email": by_email, "by_name": by_name}


def guess_name_from_text(text: str) -> str:
    from .identity import guess_name_from_text as _guess

    return _guess(text)

def extract_emails_phones(text: str) -> tuple[list[str], list[str]]:
    emails = re.findall(r"(?i)\b([a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,})\b", text)
    emails = [e.lower().rstrip(".,;") for e in emails]
    emails = [e[7:] if e.startswith("e-mail-") else e for e in emails]
    uniq_e: list[str] = []
    for e in emails:
        if e not in uniq_e and "example.com" not in e:
            uniq_e.append(e)

    phones_raw = re.findall(
        r"(?:(?:\+|00)\d{1,3}[\s\-.]*)?(?:\(?\d{2,5}\)?[\s\-.]*)?\d{3,5}[\s\-.]?\d{3,5}(?:[\s\-.]?\d{2,5})?",
        text,
    )
    phones: list[str] = []
    for raw in phones_raw:
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 10 or len(digits) > 15:
            continue
        if re.fullmatch(r"20\d{2}", digits) or re.fullmatch(r"19\d{2}", digits):
            continue
        if digits.startswith("0") and len(digits) == 11:
            ph = "+91" + digits[1:]
        elif len(digits) == 10 and digits[0] in "6789":
            ph = "+91" + digits
        elif raw.strip().startswith("+"):
            ph = "+" + digits
        else:
            ph = digits
        if ph not in phones:
            phones.append(ph)
    return uniq_e, phones
