"""Philippine government ID numbers hidden from text before it goes to an AI model.

A second guard behind ilovelawyer-api, which masks PH ID numbers in everything it sends here
(src/utils/personal-number-mask.ts). This copy covers the paths that don't come through the API's
text: PH analyze_document reads files from S3 itself, and the PH persona's user_input. Keep the two
copies' patterns and tests the same (tests/test_pii_mask.py mirrors the API's
test/personal-number-mask.spec.ts), as ph_legal_query.py does with its API twin.

Formats, from each issuing agency's own published material (checked 27 Dec 2026):
- PhilSys Number (PSN) 12 digits, PhilSys Card Number (PCN) 16 digits (PSA).
- TIN 9 digits, with a 3-digit (older) or 5-digit (current) branch code (BIR RMC 58-91; BIR Form
  2550-DS guidelines, January 2025).
- SSS number 10 digits written 2-7-1 (SSS MySSS registration guide, May 2022).
- PhilHealth PIN 12 digits written 2-9-1 (PhilHealth Claim Form 1 guidelines).
- Pag-IBIG MID 12 digits (Pag-IBIG Member's Data Form HQP-PFF-039).

A bare run of digits is hidden only right after a label, so G.R. numbers, case numbers, amounts and
phone numbers stay. SSS 2-7-1, PhilHealth 2-9-1 and a TIN with its branch code are hidden unlabelled.
"""
import re
from typing import Dict, Tuple

HIDDEN_LABEL = {
    "PHILSYS": "[PhilSys number hidden]",
    "TIN": "[TIN hidden]",
    "SSS": "[SSS number hidden]",
    "PHILHEALTH": "[PhilHealth number hidden]",
    "PAGIBIG": "[Pag-IBIG MID hidden]",
}

# Same order and patterns as the API's LABELLED list.
_LABELLED = [
    ("PHILSYS", r"(?:[Pp]hil[Ss]ys(?:\s+[Cc]ard)?(?:\s+[Nn]umber)?|PhilID|PSN|PCN|[Nn]ational\s+ID)", (12, 16)),
    ("TIN", r"(?:TIN|[Tt]ax(?:payer)?\s+[Ii]dentification\s+[Nn](?:o\.?|umber))", (9, 12, 14)),
    ("SSS", r"(?:SSS|SS\s+[Nn]o\.?|SS\s+[Nn]umber|[Ss]ocial\s+[Ss]ecurity\s+[Nn](?:o\.?|umber))", (10,)),
    ("PHILHEALTH", r"(?:[Pp]hil[Hh]ealth(?:\s+(?:PIN|ID|[Nn]o\.?|[Nn]umber))?)", (12,)),
    ("PAGIBIG", r"(?:[Pp]ag-?[Ii][Bb][Ii][Gg](?:\s+(?:MID|ID|[Nn]o\.?|[Nn]umber))?|HDMF|MID)", (12,)),
]
_CONNECTOR = r"[^\d\n]{0,24}?"
_NUMBER = r"\d(?:[ .-]?\d){8,15}"
_LABELLED_PATTERNS = [
    (kind, re.compile(rf"(?<![A-Za-z])({label})({_CONNECTOR})({_NUMBER})(?!\d)"), lengths)
    for kind, label, lengths in _LABELLED
]
_UNLABELLED = [
    ("SSS", re.compile(r"(?<![\d-])\d{2}-\d{7}-\d(?![\d-])")),
    ("PHILHEALTH", re.compile(r"(?<![\d-])\d{2}-\d{9}-\d(?![\d-])")),
    ("TIN", re.compile(r"(?<![\d-])\d{3}-\d{3}-\d{3}-(?:\d{5}|\d{3})(?![\d-])")),
]


def mask_ph_id_numbers(text: str) -> Tuple[str, Dict[str, int]]:
    """(masked text, {kind: count}). Counts only: the values are never returned."""
    if not text or not any(ch.isdigit() for ch in text):
        return text, {}
    hits: Dict[str, int] = {}
    out = text
    for kind, pattern, lengths in _LABELLED_PATTERNS:
        def _labelled(match, kind=kind, lengths=lengths):
            label, connector, number = match.group(1), match.group(2), match.group(3)
            if len(re.sub(r"\D", "", number)) not in lengths:
                return match.group(0)
            hits[kind] = hits.get(kind, 0) + 1
            return f"{label}{connector}{HIDDEN_LABEL[kind]}"
        out = pattern.sub(_labelled, out)
    for kind, pattern in _UNLABELLED:
        def _bare(_match, kind=kind):
            hits[kind] = hits.get(kind, 0) + 1
            return HIDDEN_LABEL[kind]
        out = pattern.sub(_bare, out)
    return out, hits


def mask_ph_text(text: str) -> str:
    """mask_ph_id_numbers without the counts, logging how many were hidden."""
    masked, hits = mask_ph_id_numbers(text)
    if hits:
        import logging
        logging.info("PH ID numbers hidden before AI: %s", hits)
    return masked
