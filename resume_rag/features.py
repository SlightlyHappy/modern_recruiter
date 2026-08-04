"""Deterministic candidate features extracted at ingest.

Without these, every shortlist makes the LLM re-derive "how senior is this
person" from raw chunk text — expensive, and unstable across runs. These are
cheap regex/heuristic reads computed once and stored on the person record, so
tools can pre-sort and filter before any model is called.

Everything here is evidence-bounded: when a signal is absent we record None
rather than guessing, and callers must treat None as "not evidenced".
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

CURRENT_YEAR = datetime.now().year

# Ingest prefixes every chunk with a metadata header. It must be removed before
# feature extraction: the header contains the role folder name, so leaving it in
# made every applicant to "Head of Operations" look like a head-of-function hire.
_CHUNK_HEADER_RE = re.compile(
    r"^\s*(?:\[(?:Role folder|File|Candidate|person_id|Email|Phone|Tags)[^\]]*\]\s*\n?)+",
    re.MULTILINE,
)


def strip_chunk_headers(text: str) -> str:
    return _CHUNK_HEADER_RE.sub("", text or "").strip()

# --- seniority -------------------------------------------------------------

_SENIORITY_PATTERNS: list[tuple[str, str]] = [
    ("exec", r"(?i)\b(chief executive|ceo|coo|cto|cfo|managing director|vice president|\bvp\b|president)\b"),
    ("head", r"(?i)\b(head of|director of|director,|plant head|site head|general manager|\bgm\b|country head)\b"),
    ("lead", r"(?i)\b(team lead|tech lead|principal|staff engineer|lead engineer|manager|supervisor|foreman)\b"),
    ("senior", r"(?i)\b(senior|sr\.?\s|assistant manager|deputy manager)\b"),
    ("junior", r"(?i)\b(intern|trainee|fresher|graduate engineer|apprentice|entry[- ]level)\b"),
]

_SENIORITY_RANK = {"junior": 1, "mid": 2, "senior": 3, "lead": 4, "head": 5, "exec": 6}

# --- education -------------------------------------------------------------

_EDU_PATTERNS: list[tuple[str, str]] = [
    ("phd", r"(?i)\b(ph\.?\s?d|doctorate)\b"),
    ("masters", r"(?i)\b(m\.?\s?tech|m\.?\s?e\b|m\.?\s?sc|mba|m\.?\s?b\.?\s?a|masters?|post[- ]graduate|pgdm)\b"),
    ("bachelors", r"(?i)\b(b\.?\s?tech|b\.?\s?e\b|b\.?\s?sc|bachelor|b\.?\s?com|bca|b\.?\s?a\b)\b"),
    ("diploma", r"(?i)\b(diploma|iti\b|polytechnic)\b"),
]

_EDU_RANK = {"diploma": 1, "bachelors": 2, "masters": 3, "phd": 4}

# --- location --------------------------------------------------------------

_INDIA_CITIES = [
    "bengaluru", "bangalore", "hyderabad", "chennai", "mumbai", "pune", "delhi",
    "new delhi", "gurgaon", "gurugram", "noida", "kolkata", "ahmedabad", "jaipur",
    "chandigarh", "lucknow", "kochi", "coimbatore", "nagpur", "indore", "bhopal",
    "visakhapatnam", "thiruvananthapuram", "mysuru", "mysore", "nashik", "surat",
    "vadodara", "dehradun", "guwahati", "bhubaneswar", "patna", "ranchi", "raipur",
]

_YEARS_PATTERNS = [
    r"(?i)\b(\d{1,2})\+?\s*(?:\.\d)?\s*years?\s+(?:of\s+)?(?:total\s+|overall\s+|professional\s+|work\s+|industry\s+)?experience\b",
    r"(?i)\bexperience\s*[:\-]\s*(\d{1,2})\+?\s*years?\b",
    r"(?i)\b(?:total|overall)\s+experience\s*[:\-]?\s*(\d{1,2})\+?\s*years?\b",
]

_DATE_RANGE = re.compile(
    r"(?i)\b(19|20)(\d{2})\s*(?:-|–|—|to|until|till)\s*((?:19|20)\d{2}|present|current|till date|date|now)\b"
)


def _stated_years(text: str) -> int | None:
    best: int | None = None
    for pat in _YEARS_PATTERNS:
        for m in re.finditer(pat, text):
            try:
                v = int(m.group(1))
            except Exception:
                continue
            if 0 < v <= 50:
                best = v if best is None else max(best, v)
    return best


def _span_years(text: str) -> int | None:
    """Union of employment date ranges — a floor on career length."""
    spans: list[tuple[int, int]] = []
    for m in _DATE_RANGE.finditer(text):
        start = int(m.group(1) + m.group(2))
        raw_end = m.group(3).lower()
        end = CURRENT_YEAR if not raw_end.isdigit() else int(raw_end)
        if 1960 <= start <= CURRENT_YEAR and start <= end <= CURRENT_YEAR + 1:
            spans.append((start, min(end, CURRENT_YEAR)))
    if not spans:
        return None
    spans.sort()
    merged: list[list[int]] = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    total = sum(e - s for s, e in merged)
    return total if 0 < total <= 50 else None


def years_experience(text: str) -> tuple[int | None, str]:
    """(years, source). Explicit statements beat inferred date spans."""
    stated = _stated_years(text)
    if stated is not None:
        return stated, "stated"
    span = _span_years(text)
    if span is not None:
        return span, "date_span"
    return None, "not_evidenced"


def _title_lines(text: str, max_lines: int = 40) -> list[str]:
    """Short lines near the top — where titles live, not prose."""
    out = []
    for line in text.splitlines()[:max_lines]:
        s = line.strip()
        if 2 < len(s) <= 90 and not s.endswith((".", ";")):
            out.append(s)
    return out


def seniority(text: str, years: int | None = None, years_source: str = "") -> str | None:
    # Title-like lines first: matching anywhere in prose promotes people who
    # merely *reported to* a "Head of Operations".
    for label, pat in _SENIORITY_PATTERNS:
        for line in _title_lines(text):
            if re.search(pat, line):
                return label
    # Only infer seniority from a years figure the candidate actually stated.
    # Date-span inference is badly understated on PDF-extracted resumes (median
    # 4y vs 12y for stated), so using it here manufactures fake "junior" labels.
    if years is not None and years_source == "stated":
        if years >= 12:
            return "lead"
        if years >= 6:
            return "senior"
        if years >= 2:
            return "mid"
        return "junior"
    # Last resort: anywhere in the document.
    for label, pat in _SENIORITY_PATTERNS:
        if re.search(pat, text):
            return label
    return None


def education_level(text: str) -> str | None:
    best: str | None = None
    for label, pat in _EDU_PATTERNS:
        if re.search(pat, text):
            if best is None or _EDU_RANK[label] > _EDU_RANK[best]:
                best = label
    return best


def location(text: str) -> str | None:
    head = text[:3000].lower()
    for city in _INDIA_CITIES:
        if re.search(rf"\b{re.escape(city)}\b", head):
            return city.title()
    return None


def last_title(text: str) -> str | None:
    """First plausible job title in the document head."""
    title_pat = re.compile(
        r"(?i)\b((?:senior|sr\.?|junior|jr\.?|lead|principal|chief|head|deputy|assistant)?\s*"
        r"(?:software|mechanical|design|production|project|program|operations?|sales|business|"
        r"quality|maintenance|test|flight|systems?|embedded|firmware|electrical|electronics|"
        r"manufacturing|plant|service|field|account|marketing)?\s*"
        r"(?:engineer|manager|director|officer|executive|lead|head|analyst|consultant|"
        r"technician|pilot|supervisor|coordinator|specialist|architect|developer|president))\b"
    )
    for line in _title_lines(text):
        m = title_pat.search(line)
        if m:
            t = re.sub(r"\s+", " ", m.group(1)).strip()
            # Bare nouns ("Head", "Lead", "Officer") carry no information;
            # only keep a title that has at least one qualifying word.
            if 3 < len(t) < 60 and len(t.split()) >= 2:
                return t.title()
    return None


def _squash(s: str) -> str:
    """Collapse whitespace/hyphens so 'green-field'/'green field'/'greenfield' agree."""
    return re.sub(r"[\s\-]+", "", s)


def must_have_coverage(text: str, must_have: list[str]) -> dict[str, Any]:
    """Literal keyword coverage of mandate must-haves.

    A blunt lexical check, not semantic judgement — it flags what is plainly
    absent so the model spends its attention on the ambiguous cases.
    """
    if not must_have:
        return {"checked": 0, "hit": 0, "ratio": None, "missing": [], "matched": []}
    low = (text or "").lower()
    # Compound terms are spelled inconsistently across resumes ("greenfield" vs
    # "green-field" vs "green field"); a plain substring check silently misses
    # two of those three spellings, so long tokens get a squashed fallback.
    squashed = _squash(low)
    matched, missing = [], []
    for item in must_have:
        tokens = [t for t in re.findall(r"[a-z0-9+#.]{3,}", (item or "").lower()) if t not in _STOP]
        if not tokens:
            continue
        # No extra length gate: squash only removes hyphens/whitespace, so it
        # carries no more false-positive risk than the substring check already
        # applied to every token length.
        hits = sum(1 for t in tokens if t in low or _squash(t) in squashed)
        # Require most tokens, so a two-word requirement needs both. A looser
        # rule scored "UAV manufacturing" as met by any resume saying
        # "manufacturing", which silently inflates coverage.
        need = math.ceil(len(tokens) * 0.6)
        (matched if hits >= need else missing).append(item)
    checked = len(matched) + len(missing)
    return {
        "checked": checked,
        "hit": len(matched),
        "ratio": round(len(matched) / checked, 3) if checked else None,
        "matched": matched,
        "missing": missing,
    }


_STOP = {
    "and", "the", "with", "for", "from", "you", "our", "are", "have", "has", "must",
    "should", "will", "plus", "years", "year", "experience", "strong", "good", "able",
}


def extract(text: str) -> dict[str, Any]:
    """All deterministic features for one resume."""
    text = strip_chunk_headers(text)
    yrs, yrs_src = years_experience(text)
    sen = seniority(text, yrs, yrs_src)
    return {
        "years_experience": yrs,
        "years_source": yrs_src,
        "seniority": sen,
        "seniority_rank": _SENIORITY_RANK.get(sen or "", None),
        "education_level": education_level(text),
        "last_title": last_title(text),
        "location": location(text),
        "text_chars": len(text or ""),
    }


def merge(existing: dict | None, new: dict) -> dict:
    """Merge features across a person's multiple documents, keeping strongest signals."""
    if not existing:
        return dict(new)
    out = dict(existing)
    if (new.get("years_experience") or 0) > (out.get("years_experience") or 0):
        out["years_experience"] = new.get("years_experience")
        out["years_source"] = new.get("years_source")
    if (new.get("seniority_rank") or 0) > (out.get("seniority_rank") or 0):
        out["seniority"] = new.get("seniority")
        out["seniority_rank"] = new.get("seniority_rank")
    ne, oe = new.get("education_level"), out.get("education_level")
    if ne and (not oe or _EDU_RANK.get(ne, 0) > _EDU_RANK.get(oe, 0)):
        out["education_level"] = ne
    for key in ("last_title", "location"):
        if not out.get(key) and new.get(key):
            out[key] = new[key]
    out["text_chars"] = max(out.get("text_chars") or 0, new.get("text_chars") or 0)
    return out
