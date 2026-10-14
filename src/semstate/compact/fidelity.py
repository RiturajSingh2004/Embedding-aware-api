"""Fidelity check for summaries.

PLAN.md section 8:
- Regex-extract identifiers and numbers from sources:
  order refs (ORD-\\d+), currency amounts, dates, quantities
- If any is missing from the summary, append a Keep: line
- Set fidelity_ok=0 if unrecoverable
"""

from __future__ import annotations

import re
from typing import Any

from semstate.types import Item, ViewRecord


# Patterns for identifiers and numbers to preserve
_PATTERNS = {
    "order_ref": re.compile(r"ORD-\d+", re.IGNORECASE),
    "currency": re.compile(r"\$[\d,]+(?:\.\d{2})?|\d+(?:\.\d{2})?\s*(?:dollars?|USD)", re.IGNORECASE),
    "date": re.compile(
        r"\b\d{4}-\d{2}-\d{2}\b"  # ISO dates
        r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2}(?:,\s*\d{4})?\b"
        r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
        r"|\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        re.IGNORECASE,
    ),
    "quantity": re.compile(r"\b\d+\s*[xX×]\s*\w+|\b\d+\s+(?:units?|items?|pieces?|qty)\b", re.IGNORECASE),
    "number": re.compile(r"\b\d{3,}\b"),  # 3+ digit numbers (catches amounts, refs, etc.)
    "address": re.compile(r"\b\d+\s+\w+\s+(?:St|Ave|Rd|Blvd|Dr|Ln|Way|Ct)\b", re.IGNORECASE),
}


def extract_identifiers(text: str) -> set[str]:
    """Extract all identifiers and numbers from text."""
    found: set[str] = set()
    for name, pattern in _PATTERNS.items():
        for match in pattern.finditer(text):
            found.add(match.group(0).strip())
    return found


def check_fidelity(
    summary_text: str,
    source_items: list[Item] | None = None,
    source_texts: list[str] | None = None,
) -> tuple[bool, str, set[str]]:
    """Check if a summary preserves all identifiers from its sources.

    Args:
        summary_text: The generated summary text.
        source_items: Source items (uses their text).
        source_texts: Additional source texts.

    Returns:
        Tuple of (fidelity_ok, corrected_text, missing_tokens).
    """
    # Collect all source identifiers
    source_ids: set[str] = set()
    if source_items:
        for item in source_items:
            source_ids.update(extract_identifiers(item.text))
    if source_texts:
        for text in source_texts:
            source_ids.update(extract_identifiers(text))

    if not source_ids:
        return True, summary_text, set()

    # Check which identifiers are missing from the summary
    summary_upper = summary_text.upper()
    missing: set[str] = set()
    for identifier in source_ids:
        if identifier.upper() not in summary_upper:
            missing.add(identifier)

    if not missing:
        return True, summary_text, set()

    # Append "Keep:" line with missing tokens
    keep_line = "\nKeep: " + ", ".join(sorted(missing))
    corrected = summary_text.rstrip() + keep_line

    return False, corrected, missing


def apply_fidelity_check(view_record: ViewRecord, source_items: list[Item]) -> ViewRecord:
    """Apply fidelity check to a view record, correcting if needed.

    Modifies the view record in place and returns it.
    """
    from semstate.tokens import count_tokens

    ok, corrected, missing = check_fidelity(view_record.text, source_items=source_items)
    view_record.fidelity_ok = ok
    if not ok:
        view_record.text = corrected
        view_record.n_tokens = count_tokens(corrected)
    return view_record
