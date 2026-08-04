"""Generate the synthetic sample resume corpus in samples/.

Run once, by a maintainer, whenever samples/ needs to change:
    python scripts/generate_samples.py

Every name, email, and phone number here is invented. Do not replace any of
this with real candidate data, ever.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas

SAMPLES_ROOT = Path(__file__).resolve().parent.parent / "samples"

# (role_folder, filename, format, full_text)
RESUMES: list[tuple[str, str, str, str]] = [
    (
        "Operations",
        "jordan_micallef",
        "pdf",
        "Jordan Micallef\njordan.micallef@example.com | 555-0101\n\n"
        "Head of Operations with 12 years leading multi-site manufacturing plants.\n"
        "Led a greenfield plant ramp from zero to full capacity in 14 months.\n"
        "Owned P&L for a 200-person operations team, supply chain, and logistics.\n",
    ),
    (
        "Operations",
        "casey_odonnell",
        "docx",
        "Casey O'Donnell\ncasey.odonnell@example.com | 555-0102\n\n"
        "Director of Operations, 9 years. Managed crisis response and turnaround\n"
        "for a mid-size logistics company. Cross-functional leadership with execs.\n",
    ),
    (
        "Software Engineering",
        "amara_okonkwo",
        "pdf",
        "Amara Okonkwo\namara.okonkwo@example.com | 555-0103\n\n"
        "Senior Software Engineer, 7 years. Python, React, AWS, Kubernetes.\n"
        "Led backend rearchitecture to microservices, shipped features end to end.\n",
    ),
    (
        "Software Engineering",
        "leo_fontaine",
        "txt",
        "Leo Fontaine\nleo.fontaine@example.com | 555-0104\n\n"
        "Full stack developer, 3 years. TypeScript, Node.js, SQL, Docker.\n"
        "Shipped and owned three production features from design to on-call.\n",
    ),
    (
        "Sales",
        "priya_venkatesh",
        "pdf",
        "Priya Venkatesh\npriya.venkatesh@example.com | 555-0105\n\n"
        "B2B enterprise sales, 10 years. Owned a $4M quota, built channel partner\n"
        "program, closed multi-year contracts with Fortune 500 accounts.\n",
    ),
    (
        "Sales",
        "marcus_webb",
        "docx",
        "Marcus Webb\nmarcus.webb@example.com | 555-0106\n\n"
        "Business development representative, 2 years. Built outbound pipeline,\n"
        "exceeded quota three quarters running, channel partner outreach.\n",
    ),
    (
        "Product",
        "hana_kobayashi",
        "txt",
        "Hana Kobayashi\nhana.kobayashi@example.com | 555-0107\n\n"
        "Senior Product Manager, 6 years. Owned roadmap for a B2B SaaS platform,\n"
        "ran go-to-market for two major releases, worked directly with stakeholders.\n",
    ),
    (
        "Finance",
        "diego_hernandez",
        "pdf",
        "Diego Hernandez\ndiego.hernandez@example.com | 555-0108\n\n"
        "FP&A Manager, 8 years. Owned annual budgeting and forecasting for a\n"
        "$50M business unit, led audit prep, built the financial planning model.\n",
    ),
    (
        "Human Resources",
        "fatima_alsayed",
        "docx",
        "Fatima Al-Sayed\nfatima.alsayed@example.com | 555-0109\n\n"
        "Talent Acquisition Lead, 5 years. Built recruiting pipeline and onboarding\n"
        "process for a 300-person company, owns the HRIS rollout.\n",
    ),
    (
        "Software Engineering",
        "noah_bergstrom",
        "pdf",
        "Noah Bergstrom\nnoah.bergstrom@example.com | 555-0110\n\n"
        "Staff Software Engineer, 11 years. Java, distributed systems, API design.\n"
        "Led system design for a service handling 50k requests/sec, mentored 6 engineers.\n",
    ),
]

# One image-only PDF: a page rendered as a picture, no extractable text layer,
# so ingest's "N files had no extractable text" reporting has something real to catch.
SCANNED_ROLE = "Operations"
SCANNED_NAME = "scanned_no_text_layer"


def _write_pdf(path: Path, text: str) -> None:
    c = canvas.Canvas(str(path))
    y = 800
    for line in text.splitlines():
        c.drawString(72, y, line)
        y -= 18
    c.save()


def _write_docx(path: Path, text: str) -> None:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(str(path))


def _write_txt(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _write_scanned_image_pdf(path: Path) -> None:
    img = Image.new("RGB", (600, 800), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "This resume is a picture, not real text.", fill="black")
    img_path = path.with_suffix(".png")
    img.save(img_path)

    c = canvas.Canvas(str(path))
    c.drawImage(str(img_path), 0, 0, width=600, height=800)
    c.save()
    img_path.unlink()


def main() -> None:
    for role, name, fmt, text in RESUMES:
        folder = SAMPLES_ROOT / role
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.{fmt}"
        if fmt == "pdf":
            _write_pdf(path, text)
        elif fmt == "docx":
            _write_docx(path, text)
        else:
            _write_txt(path, text)
        print(f"wrote {path}")

    scanned_folder = SAMPLES_ROOT / SCANNED_ROLE
    scanned_folder.mkdir(parents=True, exist_ok=True)
    scanned_path = scanned_folder / f"{SCANNED_NAME}.pdf"
    _write_scanned_image_pdf(scanned_path)
    print(f"wrote {scanned_path} (image-only, no text layer)")


if __name__ == "__main__":
    main()
