"""Consistent German clinical transcript normalization.

Preserves German capitalization (Groß-/Kleinschreibung), umlauts (ä/ö/ü/ß),
and clinical punctuation while cleaning whitespace and formatting inconsistencies.
"""

from __future__ import annotations

import re
import unicodedata


def normalize_german_clinical_text(text: str) -> str:
    """Normalizes German clinical reference/training text without destroying capitalization."""
    if not text:
        return ""

    out = unicodedata.normalize("NFC", text)
    # Normalize quotes and dashes
    out = out.replace("„", '"').replace("“", '"').replace("”", '"')
    out = out.replace("–", "-").replace("—", "-")
    # Standardize microgram symbol
    out = re.sub(r"\b(\d+(?:,\d+)?)\s*(?:ug|mcg)\b", r"\1 µg", out, flags=re.IGNORECASE)
    # Standardize whitespace before punctuation
    out = re.sub(r"\s+([.,:;!?])", r"\1", out)
    # Collapse multiple spaces/newlines cleanly
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def normalize_for_wer(text: str) -> str:
    """Lowercase normalization for standard WER comparison (mirrors web/src/benchmark/metrics.ts)."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text).lower()
    out = re.sub(r"[^\w\s/\-äöüß]", " ", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()
