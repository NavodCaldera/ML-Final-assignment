"""Tier 2 features: simple keyword flags mined from the seller's description (PLAN section 6).

All flags are UNVERIFIED SELLER CLAIMS. Sellers do not advertise accidents, so accident_free_claim only means "the
seller says accident-free". The keyword lists are kept here, in one place, and every list has a test.
"""

from __future__ import annotations

import re

KEYWORDS: dict[str, list[str]] = {
    "agent_maintained": [
        r"agent[\s-]*maintained", r"company[\s-]*maintained", r"full\s+service\s+records?",
        r"service\s+records?\s+(?:are\s+)?available", r"toyota\s+lanka\s+maintained", r"a\s*to\s*z\s+records?",
    ],
    "accident_free_claim": [r"accident[\s-]*free", r"non[\s-]*accident", r"no\s+accidents?", r"never\s+accident"],
    "leased": [r"\blease[ds]?\b", r"lease\s+balance", r"lease\s+settle", r"leasing\s+balance"],
    "modified": [r"\bmodified\b", r"body\s*kit", r"\blowered\b", r"after[\s-]*market"],
    "good_condition_claim": [
        r"mint\s+condition", r"excellent\s+condition", r"brand\s+new\s+condition", r"perfect\s+condition",
    ],
}
OWNER_PATTERNS: list[tuple[int, str]] = [
    (1, r"\b(?:1st|first|one|single)\s+owner"),
    (2, r"\b(?:2nd|second|two)\s+owners?"),
    (3, r"\b(?:3rd|third|three)\s+owners?"),
]
FLAG_NAMES = ["one_owner", "owners_n", *KEYWORDS]

_COMPILED = {name: re.compile("|".join(patterns), re.IGNORECASE) for name, patterns in KEYWORDS.items()}
_OWNERS = [(n, re.compile(p, re.IGNORECASE)) for n, p in OWNER_PATTERNS]


def text_flags(text: str | None) -> dict[str, int]:
    """0/1 flags plus owners_n (0 = not stated)."""
    text = text or ""
    owners = next((n for n, pattern in _OWNERS if pattern.search(text)), 0)
    flags = {"one_owner": int(owners == 1), "owners_n": owners}
    flags.update({name: int(bool(pattern.search(text))) for name, pattern in _COMPILED.items()})
    return flags
