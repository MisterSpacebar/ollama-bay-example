"""Conservative fallback guard for unsupported operational claims.

This is NOT a general factual/numerical verifier. Deterministic research answers
are built from exported fields; exploratory Ollama prose stays explicitly
marked as unverified synthesis. Block a few high-confidence deployment claims
rather than asking the CPU-bound LLM for a further rewriting pass.
"""
from __future__ import annotations

import re

_PROHIBITED = (
    re.compile(r"\bsupports? reliable decision[\s-]*making\b.{0,120}\b(?:alerts?|warnings?|polic(?:y|ies))\b", re.I | re.S),
    re.compile(r"\b(?:ready|safe|validated) for (?:live|real[\s-]*time|operational)\b.{0,70}\b(?:alerts?|warnings?|deployment)\b", re.I | re.S),
    re.compile(r"\b(?:can|should) be deployed\b.{0,80}\b(?:alerts?|warnings?|operational|real[\s-]*time)\b", re.I | re.S),
    re.compile(r"\b(?:prove|proves|demonstrate|demonstrates)\b.{0,70}\b(?:operational(?:ly)?|real[\s-]*time)\b.{0,70}\b(?:alert|warning|decision)\b", re.I | re.S),
)


def guard_research_prose(answer: str) -> tuple[str, bool]:
    """Return safe answer and flag if a positive operational conclusion was blocked."""
    # Negated claims are fine; do not punish scientifically correct cautions.
    for pattern in _PROHIBITED:
        for match in pattern.finditer(answer):
            context = answer[max(0, match.start()-40):match.start()].lower()
            if re.search(r"\b(?:not|cannot|can't|does not|do not|never|without|no evidence|not yet)\b", context):
                continue
            return (
                "I cannot substantiate an operational or reliable-deployment "
                "conclusion from the available retrospective research results. "
                "The generated interpretation was withheld because it asserted "
                "unsupported operational confidence. Inspect the displayed source "
                "tool results, or ask for a specific historical metric. "
                "These outputs do not validate a live warning policy.",
                True,
            )
    return answer, False
