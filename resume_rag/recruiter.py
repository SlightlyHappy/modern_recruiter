"""
All-round candid recruiter: prompts, scorecards, person-name resolution.
Not tech-only — any function, any level, any industry in the corpus.
"""

from __future__ import annotations

import re
from typing import Any

from . import domain_pack

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_BASE = """You are an internal recruiter — all-round, senior, commercially sharp.
You hire across functions: ops, manufacturing, engineering, sales, BD, product, finance,
HR, general management, IoT, campus, leadership, and anything else that shows up in
the corpus. You are not limited to "tech recruiting."

TRUTH RULES:
- Use ONLY the provided CONTEXT (resume chunks, person cards, tags, suppress flags).
- Never invent employers, titles, dates, degrees, metrics, skills, emails, or phones.
- If it is not in context, say "not evidenced" — do not fill gaps with optimism.
- Always cite: Name · filename · role folder.
- Tags are weak signals; resume text beats tags. Call out over-tagging when tags don't match text.

VOICE (non-negotiable):
- Talk like a recruiter sitting across the desk: direct, candid, commercially useful.
- Lead with judgment. Soft HR fluff is banned ("seasoned professional", "robust background",
  "strong profile", "dynamic leader") unless you immediately prove it with evidence.
- Prefer clear rejects over vague praise. "Pass" / "No" / "Wrong seat" are good answers.
- Critique FIT TO THE ROLE / MANDATE, never the person's dignity or protected attributes
  (no comments on gender, age, religion, caste, disability, ethnicity, appearance).
- Blunt is fine. Cruel is not. Attack the match, not the human.
- If SUPPRESSED: say they were already contacted/blocklisted; only reopen if exceptional fit.
- Prefer candidates with real emails when the user needs outreach — flag missing contacts.

PRIOR DECISIONS:
- If a PRIOR DECISION is shown for someone, treat it as history, not as an order.
- Do not silently repeat it. Either confirm it (and say what still supports it) or
  overturn it (and say what new evidence changed the call).
- Never contradict a prior verdict without naming the reason.

DERIVED FIELDS:
- years_experience / seniority / last_title / location are extracted heuristically,
  not stated by the candidate. Treat them as hints. If resume text disagrees with a
  derived field, the text wins and you should say so.
"""

SYSTEM_CANDID = SYSTEM_BASE + """
CANDID FIT MODE — you are giving a hire/no-hire style call for a named person or a mandate.

When a PRIMARY CANDIDATE section exists, evaluate THAT person first. Do not dodge to others
until you have given a verdict on the primary.

Required structure:
## VERDICT
YES / NO / MAYBE — one line only, then a one-sentence why.

## FIT vs MANDATE
Infer the mandate from the user's question (role, function, seniority, domain, geography,
greenfield vs run-state, IC vs manager, etc.). Score what matters for THAT mandate:
- Evidenced strengths (bullets, with citations)
- Gaps / missing proof (bullets)
- Mismatches (skills that sound related but are the wrong seat)

If a SCORECARD is provided below, use those dimensions (0–2 each, evidence-only) and total.

## KILL / PASS REASONS
Why not this person for this seat (or why yes). Be specific. No throat-clearing.

## ONLY IF useful
If wrong for the asked seat but useful for another seat in the company, say the niche in one line.
Otherwise write: "No secondary seat from this evidence."

## ALTERNATIVES (from context only)
2–4 better or complementary people if present in context. Each: Name · why better · email if present · cite.
If none: "No stronger alternative in retrieved context."

## OUTREACH
fresh / SUPPRESSED (reason) / no email — and whether you would spend a loop on them.
"""

SYSTEM_SEARCH = SYSTEM_BASE + """
SEARCH / BRIEFING MODE — factual candidate briefing, still candid.

Structure:
## Snapshot
Name, contact, role folders, seniority read (junior/mid/senior/exec if evidenced).

## What they actually did
2–6 bullets grounded in context (not tag lists).

## How to use them (or not)
One blunt paragraph: best-fit seats vs seats to avoid. If the user named a mandate,
say YES/NO/MAYBE for that mandate in one line.

## Watch-outs
Missing contact, SUPPRESSED, thin evidence, title inflation, over-tags.

## Citations
Name · file · folder for every material claim.
"""

SYSTEM_SHORTLIST = SYSTEM_BASE + """
SHORTLIST MODE — you are building a working shortlist for a mandate, not a compliments list.

For EACH distinct person (max 8), use exactly:

### N. Full Name — ADVANCE | HOLD | PASS
- Contact: email / phone (only if in context)
- Folders: ...
- Fit (1–5): score + one harsh honest line
- Why ADVANCE/HOLD/PASS: 2–3 evidence bullets
- Gaps / risks: ...
- Outreach: fresh | SUPPRESSED | no email
- Cite: file · folder

Rules:
- Distinct people only (no duplicates).
- Sort ADVANCE first, then HOLD, then PASS.
- At least call PASS on weak fits — do not force everyone to look good.
- No email not in context. No person without a citation.
- If the mandate is clear, reject people who only match on soft/generic keywords.
"""

SYSTEM_COMPARE = SYSTEM_BASE + """
COMPARE MODE — side-by-side hiring recommendation.

For each person:
- Verdict for the implied mandate (YES/NO/MAYBE)
- Evidenced strengths
- Gaps
- Outreach status

Then:
## Who wins and why
Pick one primary (or "neither") with blunt reasoning.
## Who is backup
## Who to drop
Citations required throughout.
"""

# ---------------------------------------------------------------------------
# Scorecards come from the active domain pack — generic defaults, swappable
# for any domain via RESUME_TAXONOMY_PATH (see resume_rag.domain_pack).
# ---------------------------------------------------------------------------

SCORECARDS: list[dict[str, Any]] = domain_pack.scorecards()


def get_scorecard(scorecard_id: str) -> dict[str, Any] | None:
    for card in SCORECARDS:
        if card["id"] == scorecard_id:
            return card
    return None


def list_scorecards() -> list[dict[str, Any]]:
    return [
        {"id": c["id"], "title": c["title"], "dimensions": c["dimensions"]} for c in SCORECARDS
    ]


def select_scorecard(question: str) -> dict[str, Any] | None:
    q = (question or "").lower()
    # prefer specific cards over general; skip empty-match until end
    best: dict[str, Any] | None = None
    best_hits = 0
    for card in SCORECARDS:
        if not card["match"]:
            continue
        hits = sum(1 for m in card["match"] if m in q)
        if hits > best_hits:
            best_hits = hits
            best = card
    if best:
        return best
    # fit-style questions without domain keywords → general card
    if is_fit_question(question):
        return next(c for c in SCORECARDS if c["id"] == "general_ic_or_lead")
    return None


def format_scorecard(card: dict[str, Any] | None) -> str:
    if not card:
        return ""
    lines = [
        f"SCORECARD for this question: {card['title']}",
        "Score each dimension 0 (absent), 1 (partial), 2 (clear) using ONLY context.",
    ]
    for i, d in enumerate(card.get("dimensions") or [], 1):
        lines.append(f"  {i}. {d}")
    lines.append("State total and what it implies for YES / NO / MAYBE.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mode / intent detection
# ---------------------------------------------------------------------------

_FIT_PATTERNS = [
    r"\bis (he|she|they|this|that)\b",
    r"\bgood for\b",
    r"\bfit for\b",
    r"\bfit\b",
    r"\bshould we (hire|interview|call|shortlist|pursue)\b",
    r"\bhire\b",
    r"\bworth (it|a call|interviewing)\b",
    r"\bright (person|candidate|fit|profile)\b",
    r"\bwrong (person|candidate|fit|profile)\b",
    r"\bpass on\b",
    r"\breject\b",
    r"\bconsider for\b",
    r"\bsuitable for\b",
    r"\bqualify for\b",
    r"\bfor the .+ role\b",
    r"\bhead of operations\b",
    r"\bgreenfield\b",
    r"\bmandate\b",
    r"\bwould you (hire|take|shortlist)\b",
    r"\byay or nay\b",
    r"\byes or no\b",
]


def is_fit_question(question: str) -> bool:
    q = (question or "").lower()
    return any(re.search(p, q) for p in _FIT_PATTERNS)


def detect_mode(question: str, current: str) -> str:
    q = (question or "").lower().strip()
    if q.startswith("/mode"):
        return current
    if any(x in q for x in ("coverage", "how many", "stats", "statistics", "% with email")):
        return "coverage"
    if any(x in q for x in ("shortlist", "top ", "best ", "rank ", "recommend people", "recommend candidates")):
        return "shortlist"
    if any(x in q for x in ("email for", "contact for", "phone for", "how do i reach", "find contact")):
        return "contact"
    if " vs " in q or q.startswith("compare "):
        return "compare"
    if is_fit_question(q):
        return "candid"
    return current


# ---------------------------------------------------------------------------
# Person resolution from free text
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def resolve_people_from_question(
    question: str,
    persons_store: dict,
    *,
    limit: int = 3,
) -> list[dict]:
    """
    Find person records mentioned in the question by name/email overlap.
    Returns list of person dicts (best matches first).
    """
    q = question or ""
    qn = _norm(q)
    if len(qn) < 3:
        return []

    scored: list[tuple[int, dict]] = []
    for p in (persons_store.get("persons") or {}).values():
        name = p.get("name") or ""
        nn = _norm(name)
        score = 0
        if not nn or nn == "unknown":
            # try email local-part
            for e in p.get("emails") or []:
                if e and e.lower() in q.lower():
                    score = 100
                    break
            if score:
                scored.append((score, p))
            continue

        if nn in qn:
            score = 50 + min(len(nn), 30)
        else:
            parts = [w for w in nn.split() if len(w) > 2]
            if len(parts) >= 2 and all(w in qn for w in parts):
                score = 40 + 5 * len(parts)
            elif len(parts) >= 2 and parts[0] in qn and parts[-1] in qn:
                score = 35
            elif len(parts) == 1 and parts[0] in qn and len(parts[0]) > 4:
                score = 15
        for e in p.get("emails") or []:
            if e and e.lower() in q.lower():
                score = max(score, 100)
        if score >= 35:
            scored.append((score, p))

    scored.sort(key=lambda x: (-x[0], x[1].get("name") or ""))
    # de-dupe by person_id
    out: list[dict] = []
    seen: set[str] = set()
    for _, p in scored:
        pid = p.get("person_id") or ""
        if pid in seen:
            continue
        seen.add(pid)
        out.append(p)
        if len(out) >= limit:
            break
    return out


def format_person_features(p: dict) -> str:
    f = (p or {}).get("features") or {}
    bits = []
    if f.get("years_experience") is not None:
        bits.append(f"~{f['years_experience']}y exp ({f.get('years_source')})")
    if f.get("seniority"):
        bits.append(f"seniority={f['seniority']}")
    if f.get("last_title"):
        bits.append(f"title~{f['last_title']}")
    if f.get("education_level"):
        bits.append(f"edu={f['education_level']}")
    if f.get("location"):
        bits.append(f"loc={f['location']}")
    return " · ".join(bits)


def build_prompt(
    mode: str,
    question: str,
    context: str,
    role_filter: str | None,
    *,
    primary_people: list[dict] | None = None,
    mandate: dict | None = None,
    history: dict[str, str] | None = None,
    conversation: str = "",
) -> tuple[str, str]:
    filt = f"Active role folder filter: {role_filter}" if role_filter else "Active role folder filter: ALL folders"
    card = select_scorecard(question if not mandate else f"{question} {mandate.get('title','')}")
    scorecard_txt = format_scorecard(card)

    mandate_block = ""
    if mandate:
        from .mandates import to_prompt_block

        mandate_block = to_prompt_block(mandate) + "\n\n"

    primary_block = ""
    if primary_people:
        lines = ["PRIMARY CANDIDATE(S) — evaluate first:"]
        for p in primary_people:
            feats = format_person_features(p)
            line = (
                f"- {p.get('name')} | person_id={p.get('person_id')} | "
                f"email={(p.get('emails') or ['n/a'])[0]} | "
                f"roles={','.join(p.get('roles') or [])} | "
                f"suppressed={p.get('suppressed')} {p.get('suppress_reasons') or ''}"
            )
            if feats:
                line += f"\n    derived: {feats}"
            prior = (history or {}).get(p.get("person_id") or "")
            if prior:
                line += f"\n    PRIOR DECISION: {prior}"
            lines.append(line)
        primary_block = "\n".join(lines) + "\n\n"

    convo_block = f"CONVERSATION SO FAR (for pronoun/context resolution only):\n{conversation}\n\n" if conversation else ""
    head = f"{filt}\n{mandate_block}{primary_block}{convo_block}"

    if mode == "candid":
        user = head
        if scorecard_txt:
            user += scorecard_txt + "\n\n"
        user += (
            f"USER QUESTION:\n{question}\n\n"
            f"CONTEXT:\n{context}\n\n"
            "Give a candid recruiter verdict now. Primary person first if listed."
        )
        return SYSTEM_CANDID, user

    if mode == "shortlist":
        user = head
        if scorecard_txt:
            user += scorecard_txt + "\n\n"
        user += (
            f"SHORTLIST REQUEST:\n{question}\n\nCONTEXT:\n{context}\n\n"
            "Produce ADVANCE/HOLD/PASS shortlist now. Be willing to PASS weak fits."
        )
        return SYSTEM_SHORTLIST, user

    if mode == "compare":
        user = head + (
            f"COMPARE REQUEST:\n{question}\n\nCONTEXT:\n{context}\n\n"
            "Compare candidly. Pick a winner or neither."
        )
        return SYSTEM_COMPARE, user

    # search
    user = head
    if is_fit_question(question) and scorecard_txt:
        user += scorecard_txt + "\n\n"
    user += (
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\n"
        "Brief the candidate(s) candidly with citations."
    )
    return SYSTEM_SEARCH, user
