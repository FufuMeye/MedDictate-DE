"""Pure-Python German number-to-words & FastConformer-115M vocabulary normalizer.

Why this exists:
`nvidia/stt_de_fastconformer_hybrid_large_pc` uses a 1024-token SentencePiece vocabulary
whose character inventory is strictly:
    ',.?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzÄÖÜßäöü▁
It contains ZERO digits (0-9) and no :, ;, -, /, %, °, µ. Training on raw numeric strings
like "Metoprolol 47,5 mg 1-0-1" turns every digit into <unk>, teaching the transducer to
DELETE spoken numbers!

Converting training transcripts into spoken German words guarantees 0% <unk> digit loss
during Colab fine-tuning; in the browser, `web/src/postprocess/germanItn.ts` converts the
model's spoken German numbers back into crisp clinical notation ("47,5 mg 1-0-1").
"""

from __future__ import annotations

import re

FASTCONFORMER_ALLOWED_CHARS = set(
    "',.?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzÄÖÜßäöü "
)

_UNITS = [
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
]

_TEENS = [
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
]

_TENS = [
    "",
    "zehn",
    "zwanzig",
    "dreißig",
    "vierzig",
    "fünfzig",
    "sechzig",
    "siebzig",
    "achtzig",
    "neunzig",
]


def int_to_german_words(n: int) -> str:
    """Converts a non-negative integer (0..999_999_999) into standard German words."""
    if n < 0:
        return "minus " + int_to_german_words(-n)
    if n < 10:
        return _UNITS[n]
    if n < 20:
        return _TEENS[n - 10]
    if n < 100:
        t, u = divmod(n, 10)
        if u == 0:
            return _TENS[t]
        u_word = "ein" if u == 1 else _UNITS[u]
        return f"{u_word}und{_TENS[t]}"
    if n < 1000:
        h, rem = divmod(n, 100)
        h_word = "einhundert" if h == 1 else f"{_UNITS[h]}hundert"
        return h_word if rem == 0 else h_word + int_to_german_words(rem)
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        th_word = "eintausend" if th == 1 else f"{int_to_german_words(th)}tausend"
        return th_word if rem == 0 else th_word + int_to_german_words(rem)
    if n < 1_000_000_000:
        m, rem = divmod(n, 1_000_000)
        m_word = "eine Million" if m == 1 else f"{int_to_german_words(m)} Millionen"
        return m_word if rem == 0 else f"{m_word} {int_to_german_words(rem)}"
    return " ".join(_UNITS[int(ch)] for ch in str(n))


def _spell_digit_seq(seq: str) -> str:
    return " ".join(_UNITS[int(ch)] for ch in seq)


def _replace_decimal(match: re.Match[str]) -> str:
    whole_s, frac_s = match.group(1), match.group(2)
    whole = int_to_german_words(int(whole_s))
    if len(frac_s) == 1:
        frac = _UNITS[int(frac_s)]
    elif len(frac_s) == 2 and not frac_s.startswith("0"):
        frac = int_to_german_words(int(frac_s))
    else:
        frac = _spell_digit_seq(frac_s)
    return f"{whole} Komma {frac}"


def _replace_integer(match: re.Match[str]) -> str:
    raw = match.group(0)
    # Preserve leading-zero codes digit by digit (e.g., "0815")
    if len(raw) > 1 and raw.startswith("0"):
        return _spell_digit_seq(raw)
    val = int(raw)
    if 1900 <= val <= 1999:
        hundreds, rem = divmod(val, 100)
        prefix = f"{int_to_german_words(hundreds)}hundert"
        return prefix if rem == 0 else prefix + int_to_german_words(rem)
    return int_to_german_words(val)


def normalize_for_fastconformer_115m(text: str) -> str:
    """Converts clinical German text into 100% FastConformer-115M in-vocabulary words.

    Guarantees zero digits (0-9) and zero out-of-vocabulary symbols.
    """
    out = text.strip()
    if not out:
        return ""

    # 1. Clinical abbreviations containing digits or special symbols
    replacements = [
        (r"\bSpO2\b", "Sauerstoffsättigung"),
        (r"\bO2\b", "Sauerstoff"),
        (r"\bCO2\b", "Kohlendioxid"),
        (r"\bCOVID-?19\b", "Covid neunzehn"),
        (r"\bHbA1c\b", "HbA eins c"),
        (r"\bRR\b", "Blutdruck"),
        (r"\bmg/dl\b", "Milligramm pro Deziliter"),
        (r"\bmg/l\b", "Milligramm pro Liter"),
        (r"\bmmol/l\b", "Millimol pro Liter"),
        (r"\bU/l\b", "Units pro Liter"),
        (r"\bmmHg\b", "Millimeter Quecksilbersäule"),
        (r"/min\b", " pro Minute"),
        (r"°\s*C\b", " Grad Celsius"),
        (r"\bµg\b|\bmcg\b", "Mikrogramm"),
        (r"\bmg\b", "Milligramm"),
        (r"\bml\b", "Milliliter"),
        (r"\bIE\b", "internationale Einheiten"),
        (r"%", " Prozent"),
    ]
    for pattern, repl in replacements:
        out = re.sub(pattern, repl, out)

    # 2. Dosing schedules: 1-0-1-0 or 1-0-1 -> eins null eins
    out = re.sub(
        r"\b(\d)-(\d)-(\d)-(\d)\b",
        lambda m: " ".join(_UNITS[int(m.group(i))] for i in range(1, 5)),
        out,
    )
    out = re.sub(
        r"\b(\d)-(\d)-(\d)\b",
        lambda m: " ".join(_UNITS[int(m.group(i))] for i in range(1, 4)),
        out,
    )

    # 3. Blood pressure & numeric ratios: 135/85 -> einhundertfünfunddreißig zu fünfundachtzig
    out = re.sub(
        r"\b(\d{2,3})\s*/\s*(\d{2,3})\b",
        lambda m: f"{int_to_german_words(int(m.group(1)))} zu {int_to_german_words(int(m.group(2)))}",
        out,
    )

    # 4. German thousands separators: 1.000 -> 1000
    out = re.sub(r"\b(\d{1,3})\.(\d{3})\b", r"\1\2", out)

    # 5. Decimals with comma or dot (47,5 or 0.9)
    out = re.sub(r"\b(\d+)[,.](\d+)\b", _replace_decimal, out)

    # 6. Compound hyphenated numbers like "68-jährige" or "beta-1a"
    out = re.sub(
        r"\b(\d+)-([A-Za-zÄÖÜäöüß]+)\b",
        lambda m: f"{int_to_german_words(int(m.group(1)))} {m.group(2)}",
        out,
    )
    out = re.sub(
        r"\b([A-Za-zÄÖÜäöüß]+)-(\d+)([A-Za-zÄÖÜäöüß]*)\b",
        lambda m: f"{m.group(1)} {int_to_german_words(int(m.group(2)))}"
        + (f" {m.group(3)}" if m.group(3) else ""),
        out,
    )

    # 7. Remaining integers
    out = re.sub(r"\d+", _replace_integer, out)

    # 8. Normalize punctuation outside FastConformer's exact vocab
    out = out.replace(";", ",").replace(":", ",").replace("!", ".")
    out = out.replace("–", " ").replace("—", " ").replace("-", " ").replace("/", " ")
    out = out.replace("„", "").replace("“", "").replace('"', "").replace("(", " ").replace(")", " ")

    # Filter strictly to allowed FastConformer characters
    out = "".join(ch if ch in FASTCONFORMER_ALLOWED_CHARS else " " for ch in out)
    out = re.sub(r"\s+([,.?])", r"\1", out)
    out = re.sub(r"([,.?]){2,}", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out
