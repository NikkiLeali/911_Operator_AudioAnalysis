"""Frozen development-set role criterion, before held-out evaluation.

Version 1 uses the same opening segments, normalization, and expressions as the
71-call exploratory comparison. It does not use the pilot inference method.
"""

import re
from collections import defaultdict

VERSION = "development_three_categories_v1"
PATTERNS = {
    "service_greeting": re.compile(
        r"\b(?:911|9[ -]1[ -]1|nine\s+one\s+one|police\s*[,/]?\s*"
        r"(?:or\s+|and\s+)?fire\s*[,/]?\s*(?:(?:and|or)\s+)?medical)\b"
    ),
    "location_request": re.compile(
        r"\b(?:(?:address|location)\s+of\s+(?:your|the)\s+emergency|"
        r"what(?:'s| is)\s+(?:the\s+|your\s+)?(?:address|location)|"
        r"where\s+are\s+you\s+(?:at|located))\b"
    ),
    "callback_request": re.compile(
        r"\b(?:what(?:'s| is)\s+(?:the\s+|your\s+|a\s+)?"
        r"(?:phone|telephone|callback|call back)\s+number|"
        r"(?:phone\s+|telephone\s+)?number\s+(?:that\s+)?"
        r"(?:you're|you are)\s+calling\s+from|"
        r"(?:phone|telephone)\s+number.{0,50}\bdisconnected)\b"
    ),
}


def assess_opening(segments):
    evidence = defaultdict(list)
    for segment in segments:
        speaker = segment["speaker"]
        if speaker is None:
            continue
        speaker = speaker.upper()
        text = segment["text"].lower().replace("’", "'")
        for category, pattern in PATTERNS.items():
            if pattern.search(text):
                evidence[speaker].append({
                    "category": category,
                    "start": segment["start"],
                    "end": segment["end"],
                })
    counts = {
        speaker: len({item["category"] for item in matches})
        for speaker, matches in evidence.items()
    }
    qualified = sorted(speaker for speaker, count in counts.items() if count >= 2)
    return {
        "status": "assigned" if len(qualified) == 1 else (
            "ambiguous" if qualified else "unresolved"
        ),
        "candidate": qualified[0] if len(qualified) == 1 else None,
        "cue_counts": counts,
        "evidence": dict(evidence),
        "validated": False,
    }
