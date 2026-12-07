"""Normalise contractor names so spelling variants of one firm map to one key.

Conservative on purpose: it removes honorifics, legal-form words and punctuation,
but never merges different trading names (e.g. "Traders" vs "Enterprise").
Generic names that two different firms might share ("S M Enterprise") are a
known limitation; analyses that compare contractors within one procuring
entity are much less affected than national counts.
"""

from __future__ import annotations

import re

_PREFIX = re.compile(r"^(m\s*/\s*s|messrs|mess|ms|mr|mrs|md\s*/\s*s)\b\.?\s*", re.IGNORECASE)
_LEGAL = re.compile(
    r"\b(pvt|private|ltd|limited|plc|inc|incorporated|corp|corporation)\b\.?", re.IGNORECASE
)
_JV = re.compile(r"\(?\s*(joint\s+venture|j\s*\.?\s*v\s*\.?\s*c?\s*a?)\s*\)?", re.IGNORECASE)
_NONWORD = re.compile(r"[^0-9a-z]+")
_SPACES = re.compile(r"\s+")


def contractor_key(name: str | None) -> str | None:
    if not name:
        return None
    s = name.strip().lower()
    s = s.replace("&", " and ")
    for _ in range(2):  # "M/S. Ms. ..." occasionally doubled
        s = _PREFIX.sub("", s).strip()
    is_jv = bool(_JV.search(s))
    s = _JV.sub(" ", s)
    s = _LEGAL.sub(" ", s)
    s = _NONWORD.sub(" ", s)
    # join runs of single letters: "s m enterprise" -> "sm enterprise"
    s = re.sub(r"\b([a-z0-9])\s+(?=[a-z0-9]\b)", r"\1", s)
    s = _SPACES.sub(" ", s).strip()
    if not s:
        return None
    return s + (" jv" if is_jv else "")
