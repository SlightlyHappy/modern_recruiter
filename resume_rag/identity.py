"""Person identity: name cleanup, person_id, de-dupe keys."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

NAME_BLOCKLIST = {
    "resume",
    "curriculum vitae",
    "cv",
    "profile",
    "contact",
    "contact information",
    "objective",
    "summary",
    "professional summary",
    "executive summary",
    "executive profile",
    "personal details",
    "personal information",
    "about me",
    "about",
    "skills",
    "skill set",
    "core competencies",
    "education",
    "experience",
    "work experience",
    "career timeline",
    "project leadership roles",
    "portfolio",
    "management",
    "marketing",
    "fresher",
    "aeronautical engineer",
    "key projects",
    "online profile",
    "professional skills",
    "email",
    "phone",
    "mobile",
    "address",
    "declaration",
    "references",
    "hobbies",
    "interests",
    "languages",
    "certifications",
    "achievements",
    "projects",
    "technical skills",
    "soft skills",
    "career objective",
    "work culture.",
    "capabilities.",
    "development.",
    "commercial",
    "calibre.",
    "and",
    "important milestones.",
    "customer relations to drive business",
    "years of technical experience",
    "my career so far",
    "profile summary",
    "cybersecurity capacity building.",
    "-",
}

_RANK_PREFIX = re.compile(
    r"^(?:(?:Lt\.?\s*)?(?:Col|Cdr|Cmde|Capt|Maj|Gen|Wg\.?\s*Cdr|Sqn\.?\s*Ldr|Flt\.?\s*Lt|"
    r"Sgt|Cpl|Air\s*Cmde|Brig|Lt\.?\s*Gen|Maj\.?\s*Gen|Sub\.?\s*Lt|"
    r"Colonel|Lieutenant|Commander|Captain|Major|Wing\s*Commander|Squadron\s*Leader)"
    r"\.?\s+)+",
    re.I,
)
_VETERAN_SUFFIX = re.compile(r"\s*[\(\[]?\s*(?:retd?\.?|veteran|ret'd|retired)\s*[\)\]]?\s*$", re.I)


def is_bad_name(name: str) -> bool:
    n = (name or "").strip().lower().rstrip(".")
    if not n or len(n) < 2:
        return True
    if n in NAME_BLOCKLIST:
        return True
    if any(n.startswith(b) for b in ("http", "www.", "linkedin")):
        return True
    if re.search(r"\d{5,}", n):
        return True
    if "@" in n:
        return True
    words = n.split()
    if len(words) > 6:
        return True
    # single generic words
    if len(words) == 1 and n in NAME_BLOCKLIST:
        return True
    return False


def clean_name(name: str) -> str:
    name = (name or "").strip()
    name = re.sub(r"\s+", " ", name)
    name = name.strip("|-–—•·:,;")
    if is_bad_name(name):
        return ""
    # title case if ALL CAPS
    if name.isupper() and len(name) > 3:
        name = name.title()
    return name


def name_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    # LinkedIn style: Name_Name_2026-07-16T...
    stem = re.sub(r"_\d{4}-\d{2}-\d{2}T.*$", "", stem)
    stem = re.sub(r"__+", "_", stem)
    # drop pure numeric ids
    if re.fullmatch(r"\d+", stem):
        return ""
    # remove (Retd.) style already in stem
    raw = stem.replace("_", " ").replace("-", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    # strip trailing junk tokens
    raw = re.sub(r"\s+\d{10,}.*$", "", raw)
    raw = _VETERAN_SUFFIX.sub("", raw).strip()
    # keep rank in display name optionally
    candidate = clean_name(raw)
    if candidate:
        return candidate
    # try without rank
    no_rank = _RANK_PREFIX.sub("", raw).strip()
    return clean_name(no_rank)


def guess_name_from_text(text: str) -> str:
    for line in text.splitlines()[:25]:
        line = line.strip()
        if not line or len(line) > 70:
            continue
        if is_bad_name(line):
            continue
        if "@" in line or re.search(r"\d{8,}", line):
            continue
        if re.match(r"^[A-Za-z][A-Za-z .'\-]{2,55}$", line) and 1 <= len(line.split()) <= 5:
            cleaned = clean_name(line)
            if cleaned:
                return cleaned
    return ""


def resolve_name(
    *,
    text_guess: str = "",
    filename: str = "",
    csv_name: str = "",
    email: str = "",
) -> str:
    for candidate in (csv_name, name_from_filename(filename), text_guess):
        c = clean_name(candidate)
        if c:
            return c
    if email and "@" in email:
        local = email.split("@", 1)[0]
        local = re.sub(r"[._\d]+", " ", local).strip()
        c = clean_name(local.title()) if local else ""
        if c and len(c) > 2:
            return c
    return "Unknown"


def person_id(email: str = "", phone: str = "", name: str = "", role_folder: str = "") -> str:
    email = (email or "").strip().lower()
    if email and "@" in email:
        return f"email:{email}"
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) >= 10:
        return f"phone:{digits[-10:]}"
    norm = re.sub(r"[^a-z0-9]+", "", (name or "").lower())
    if norm and norm != "unknown":
        # Name-only (not name+role): the same person applying to two roles must
        # resolve to one person. Only reached when we have neither email nor
        # phone, which is a small tail of the corpus.
        return f"name:{norm}"
    return f"anon:{hashlib.sha1(f'{name}|{role_folder}'.encode()).hexdigest()[:12]}"


def normalize_email(email: str) -> str:
    return (email or "").strip().lower().rstrip(".,;")
