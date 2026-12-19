"""Phase 3 Slot-Level Dataset Builder for Super-Small German Arztbrief SLMs (LFM2-350M / Qwen3-0.6B).

Extracts clean, leakage-free clinical section-slot training pairs from the user's
local Argon Arztbrief corpora (`train_argon4_dual_420.jsonl`, `train.jsonl`) and
builds a strictly isolated Holdout evaluation set from `benchmark_argon4_gold_40.jsonl`.

Key Clinical Safety & Anti-Hallucination Guarantees:
  1. Zero Case-ID Leakage: All 40 holdout `case_id`s from `benchmark_argon4_gold_40.jsonl`
     are strictly excluded from train and validation splits.
  2. Prompt Parity: Training examples use the exact same German system/user prompt
     structure as `web/src/slm/slotPrompts.ts` (draft + polish modes).
  3. Fact-Guard Filtering: Every `(input, target)` pair is audited by a Python mirror
     of `web/src/letter/clinicalFactGuard.ts` (numbers/dosages, negations, IMPP-651 drugs).
     Pairs where the teacher output invented numbers or drugs not grounded in the input
     are rejected so the 243-480 MB student learns 0 % hallucination behavior.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = Path(r"C:\My Web Sites\Leitlinien")
DEFAULT_OUT_DIR = ROOT / "ml" / "data" / "arztbrief_slots"
IMPP_LEXICON_PATH = ROOT / "ml" / "lexicon" / "arzneistoffe_de_v2.json"

# ---------------------------------------------------------------------------
# 1. Clinical Fact-Guard (1:1 Python mirror of web/src/letter/clinicalFactGuard.ts)
# ---------------------------------------------------------------------------

CLINICAL_NUMBER_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?"
    r"(?:\s*(?:mg/dl|mmol/l|g/dl|U/l|mg|µg|ug|mcg|ml|l|mmHg|/min|°C|%|IE|IU|J\.|Jahre))?",
    re.IGNORECASE,
)

NEGATION_CUE_RE = re.compile(
    r"\b(kein(?:e|en|er|es|em)?|ohne|nicht|nie|niemals|verneint|ausschluss|ausgeschlossen|unauffällig|negativ)\b",
    re.IGNORECASE,
)


def load_impp_drug_lookup() -> dict[str, str]:
    data = json.loads(IMPP_LEXICON_PATH.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for key in ("primary_substances", "additional_representatives", "combinations"):
        for raw in data.get(key, []):
            for part in re.split(r"[+/()]+", raw):
                clean = part.strip()
                if len(clean) >= 6 and re.fullmatch(r"[A-Za-zÄÖÜäöüß-]+", clean):
                    out[clean.lower()] = clean
    return out


IMPP_DRUGS = load_impp_drug_lookup()


def _norm_num_core(token: str) -> str:
    m = re.search(r"\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?", token)
    if not m:
        return ""
    return re.sub(r"\s+", "", m.group(0)).replace(".", ",")


def extract_numeric_tokens(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in CLINICAL_NUMBER_RE.finditer(text or ""):
        raw = m.group(0).strip()
        core = _norm_num_core(raw)
        if not core:
            continue
        if re.fullmatch(r"\d", core) and raw == core:
            continue
        out.setdefault(core, raw)
    return out


def extract_impp_drugs(text: str) -> set[str]:
    found: set[str] = set()
    for w in re.findall(r"[A-Za-zÄÖÜäöüß-]{6,}", text or ""):
        low = w.lower()
        if low in IMPP_DRUGS:
            found.add(low)
    return found


def extract_negation_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for m in NEGATION_CUE_RE.finditer(text or ""):
        low = m.group(1).lower()
        if low.startswith("kein"):
            stem = "kein"
        elif low.startswith("ausschl") or low.startswith("ausgeschl"):
            stem = "ausschluss"
        else:
            stem = low
        counts[stem] += 1
    return counts


def audit_slot_pair(source_text: str, target_text: str) -> dict:
    src_nums = extract_numeric_tokens(source_text)
    tgt_nums = extract_numeric_tokens(target_text)
    # Ignore ICD-10 / OPS codes or standard year/ordinal citations when checking unsupported numbers
    # by stripping ICD-10 patterns like (I10.00), K80.51, G3b, S3-Leitlinie 001-020 from unsupported check
    tgt_no_codes = re.sub(r"\b[A-Z]\d{2}(?:\.\d{1,2})?!?\b", "", target_text)
    tgt_no_codes = re.sub(r"\b\d-\d{3}(?:\.\w+)?\b", "", tgt_no_codes)
    tgt_no_codes = re.sub(r"Leitlinie\s+\d{3}-\d{3}", "", tgt_no_codes, flags=re.IGNORECASE)
    tgt_nums_clean = extract_numeric_tokens(tgt_no_codes)

    unsupported_nums = [raw for core, raw in tgt_nums_clean.items() if core not in src_nums]
    dropped_nums = [raw for core, raw in src_nums.items() if core not in tgt_nums]

    src_drugs = extract_impp_drugs(source_text)
    tgt_drugs = extract_impp_drugs(target_text)
    unsupported_drugs = sorted(IMPP_DRUGS[d] for d in (tgt_drugs - src_drugs))
    dropped_drugs = sorted(IMPP_DRUGS[d] for d in (src_drugs - tgt_drugs))

    src_negs = extract_negation_counts(source_text)
    tgt_negs = extract_negation_counts(target_text)
    dropped_negs = [stem for stem, cnt in src_negs.items() if tgt_negs.get(stem, 0) < cnt]

    return {
        "unsupported_numbers": unsupported_nums,
        "dropped_numbers": dropped_nums,
        "unsupported_drugs": unsupported_drugs,
        "dropped_drugs": dropped_drugs,
        "dropped_negations": dropped_negs,
    }


# ---------------------------------------------------------------------------
# 2. Universal German Arztbrief Section Parser
# ---------------------------------------------------------------------------

CANONICAL_SLOTS = ("Diagnosen", "Anamnese", "Befund", "Diagnostik", "Verlauf", "Medikation", "Procedere")


def map_heading_to_slot(heading: str) -> str | None:
    h = heading.strip().lower()
    if any(x in h for x in ("entlassungsbericht", "entlassbericht", "klinik für", "universitätsklinikum", "gruß", "grüßen", "prozeduren")):
        return None
    if any(x in h for x in ("diagnos", "nebendiagnos", "arbeitsdiagnos")):
        return "Diagnosen"
    if any(x in h for x in ("anamnese", "vorgeschichte", "leitsymptom", "übernahmekontext")):
        return "Anamnese"
    if any(x in h for x in ("aufnahmebefund", "körperlicher", "untersuchungsbefund", "status", "befund")) and "labor" not in h and "diagnostik" not in h:
        return "Befund"
    if any(x in h for x in ("diagnostik", "labor", "bildgebung", "sonografie", "ekg", "apparat")):
        return "Diagnostik"
    if any(x in h for x in ("epikrise", "verlauf", "therapie", "beurteilung", "zusammenfassung")):
        return "Verlauf"
    if any(x in h for x in ("medikation", "entlassmedikation", "arznei")):
        return "Medikation"
    if any(x in h for x in ("procedere", "empfehlung", "weiterbehandlung", "nachsorge")):
        return "Procedere"
    return None


DELIM_HEADING_RE = re.compile(
    r"(?:===|\+\+\+)\s*([A-ZÄÖÜ][A-ZÄÖÜa-zäöüß0-9\s/\-&,().]{2,60}?)\s*(?:===|\+\+\+)"
)

LINE_HEADING_RE = re.compile(
    r"(?m)^\s*(?:#{1,3}\s*|\*{1,2})?"
    r"((?:HAUPT-\s+UND\s+NEBENDIAGNOSEN|DIAGNOSEN|ANAMNESE|AUFNAHMEBEFUND|KÖRPERLICHER\s+(?:AUFNAHME)?BEFUND|"
    r"UNTERSUCHUNGSBEFUND|DIAGNOSTIK(?:\s+UND\s+(?:LABOR|BEFUNDE))?|LABOR(?:CHEMISCHE\s+BEFUNDE)?|"
    r"THERAPIE\s+UND\s+VERLAUF|EPIKRISE(?:\s+UND\s+(?:THERAPIE)?VERLAUF)?|VERLAUF|"
    r"ENTLASS(?:UNGS)?MEDIKATION(?:\s*\([^)]*\))?|MEDIKATION|"
    r"(?:WEITERES\s+)?PROCEDERE(?:\s+UND\s+EMPFEHLUNGEN)?|EMPFEHLUNGEN(?:\s+ZUM\s+WEITEREN\s+PROCEDERE)?|"
    r"PROZEDUREN(?:\s*\(OPS\))?))"
    r"\s*(?:\*{1,2})?:?\s*$",
    re.IGNORECASE,
)

INLINE_HEADING_RE = re.compile(
    r"(?:^|\.\s+|\n)(Diagnosen|Anamnese|Aufnahmebefund|Körperlicher Befund|Befund|Labor|Diagnostik|Verlauf|Epikrise|Therapie und Verlauf|Entlassungsmedikation|Entlassmedikation|Medikation|Procedere|Empfehlungen)\s*:\s*",
)


def parse_letter_sections(letter_text: str) -> dict[str, str]:
    clean = re.sub(r"<think>[\s\S]*?</think>", "", letter_text or "").strip()
    if not clean:
        return {}

    # Strategy 1: === HEADING === or +++ HEADING +++
    delim_matches = list(DELIM_HEADING_RE.finditer(clean))
    if len(delim_matches) >= 3:
        return _slice_matches(clean, delim_matches)

    # Strategy 2: Multiline standalone headings (Gold-40 style)
    line_matches = list(LINE_HEADING_RE.finditer(clean))
    if len(line_matches) >= 3:
        return _slice_matches(clean, line_matches)

    # Strategy 3: Inline single-paragraph headings (`train.jsonl` style: "Diagnosen: ... Anamnese: ...")
    inline_matches = list(INLINE_HEADING_RE.finditer(clean))
    if len(inline_matches) >= 3:
        return _slice_matches(clean, inline_matches)

    return {}


def _slice_matches(text: str, matches: list[re.Match[str]]) -> dict[str, str]:
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        heading = m.group(1)
        slot = map_heading_to_slot(heading)
        if not slot:
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        # Strip trailing sign-off lines and ASCII divider bars
        body = re.split(r"(?i)mit\s+freundlichen(?:\s+kollegialen)?\s+grüßen", body)[0].strip()
        body = re.sub(r"^[=\-+*_]{3,}\s*|\s*[=\-+*_]{3,}$", "", body).strip()
        body = re.sub(r"\n?[=\-+*_]{4,}\n?", "\n", body).strip()
        # Restore trailing period stripped by inline ". Heading:" boundary
        if body and body[-1].isalnum() and not body.endswith(":"):
            body += "."
        alpha_chars = sum(1 for ch in body if ch.isalpha())
        if alpha_chars >= 25:
            if slot in sections:
                sections[slot] = f"{sections[slot]}\n{body}".strip()
            else:
                sections[slot] = body
    return sections


def clean_user_notes(user_prompt: str) -> str:
    txt = (user_prompt or "").strip()
    txt = re.sub(
        r"^Erstelle aus folgenden Stationsnotizen einen vollständigen internistischen Entlassbrief:\s*",
        "",
        txt,
        flags=re.IGNORECASE,
    ).strip()
    return txt


def extract_relevant_note_slice(notes: str, slot: str) -> str:
    """For long ward notes (> 1,400 chars), extracts the patient header + slot-relevant
    sub-notes so a 350M-600M browser SLM operates inside a tight ~150-350 token context."""
    notes = notes.strip()
    if len(notes) <= 1400:
        return notes

    # Split notes into labeled chunks ("Anamnese:", "Befund:", "Labor:", "Verlauf:", ...)
    chunk_re = re.compile(
        r"(?:^|\n|\.\s+)(-?\s*(?:PATIENT|AUFNAHME|Anamnese|Vorerkrankungen|Vormedikation|Befund|Aufnahmebefund|Vital(?:werte|parameter)|Labor|Sono|Sonografie|CT|MRT|EKG|Echo|Röntgen|Urin|Diagnostik|Verlauf|Therapie|OP|Eingriff|Medikation|Entlass(?:ungs)?medikation|Procedere|Empfehlung|Diagnose)[^:\n]{0,30}:)",
        re.IGNORECASE,
    )
    matches = list(chunk_re.finditer(notes))
    if not matches:
        return notes[:1400]

    header = notes[: matches[0].start()].strip()
    if not header and matches:
        header = notes[: min(300, matches[0].end() + 180)].strip()

    keywords: dict[str, tuple[str, ...]] = {
        "Diagnosen": ("patient", "aufnahme", "anamnese", "vorerkrank", "befund", "labor", "sono", "ct", "ekg", "verlauf", "diagnos"),
        "Anamnese": ("patient", "aufnahme", "anamnese", "vorerkrank", "vormedikation"),
        "Befund": ("patient", "befund", "vital", "neuro", "aufnahmebefund"),
        "Diagnostik": ("labor", "sono", "ct", "mrt", "ekg", "echo", "röntgen", "urin", "diagnostik"),
        "Verlauf": ("patient", "aufnahme", "verlauf", "therapie", "op", "eingriff", "medikation", "labor"),
        "Medikation": ("vormedikation", "medikation", "entlass", "therapie"),
        "Procedere": ("procedere", "empfehlung", "verlauf", "entlass", "medikation"),
    }
    wanted = keywords.get(slot, ())
    selected: list[str] = [header] if header else []
    for idx, m in enumerate(matches):
        label = m.group(1).lower()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(notes)
        seg = notes[m.start() : seg_end].strip()
        if any(k in label for k in wanted):
            selected.append(seg)

    combined = "\n".join(dict.fromkeys(s for s in selected if s)).strip()
    if len(combined) < 80:
        return notes[:1400]
    return combined[:1800]


# ---------------------------------------------------------------------------
# 3. Prompt Parity with web/src/slm/slotPrompts.ts
# ---------------------------------------------------------------------------

SLOT_STYLE_HINTS = {
    "Anamnese": "Formuliere 2 bis 4 sachliche deutsche Sätze im neutralen klinischen Berichts- oder Konjunktiv-I-Stil. Behalte zeitliche Angaben, Vorerkrankungen und jede Verneinung (kein/ohne/Ausschluss) exakt bei.",
    "Verlauf": "Formuliere einen sachlichen klinischen Verlaufs- bzw. Epikrise-Absatz im deutschen Arztbrief-Nominalstil (Präteritum). Übernimm alle Untersuchungen, Therapien, Zahlen und Dosierungen unverändert.",
    "Procedere": "Formuliere klare, knappe Weiterbehandlungsempfehlungen in 1 bis 3 sachlichen Sätzen oder kurzen Spiegelstrichen für die weiterbehandelnde Praxis.",
    "Diagnosen": "Strukturiere die genannten Diagnosen sauber als knappe Zeilen ohne zusätzliche Diagnosen zu erfinden.",
    "Diagnostik": "Fasse die genannten Untersuchungs- und Laborbefunde präzise im deutschen Klinikstil zusammen. Verändere keine Messwerte oder Einheiten.",
    "Befund": "Formuliere den genannten körperlichen Befund präzise und widerspruchsfrei im deutschen Arztbriefstil.",
    "Medikation": "Gib die genannten Medikamente mit exakt unveränderten Wirkstoffen und Dosierungen übersichtlich wieder.",
}


def build_draft_messages(slot: str, note_input: str, target_text: str) -> list[dict[str, str]]:
    sys_prompt = "\n".join(
        [
            "Du bist ein erfahrener deutscher Klinikarzt beim Schreiben eines Arztbriefs.",
            f'Aufgabe: Formuliere aus den Stichpunkten den Abschnitt "{slot}".',
            SLOT_STYLE_HINTS[slot],
            "STRENGE REGELN:",
            "- Verwende AUSSCHLIESSLICH die Fakten aus der Eingabe. Erfinde KEINE neuen Zahlen, Vitalwerte, Laborwerte, Diagnosen oder Medikamente.",
            "- Behalte JEDE Zahl, JEDE Dosierung, JEDEN Wirkstoff und JEDE Verneinung (kein, keine, ohne, Ausschluss) exakt bei.",
            "- Gib NUR den reinen Abschnittstext aus – keine Überschrift, keine Anrede, keine Grußformel, keine Floskeln.",
        ]
    )
    user_prompt = f"Abschnitt: {slot}\nEingabe:\n{note_input.strip()}\n\nAusgabe ({slot}):"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": target_text.strip()},
    ]


def corrupt_for_polish_task(clean_text: str, rng: random.Random) -> str:
    """Creates realistic German STT/dictation imperfections without altering clinical facts."""
    txt = clean_text
    # Drop some commas and periods, lowercase sentence starts, introduce realistic STT phrasing
    txt = re.sub(r",\s+", lambda m: " " if rng.random() < 0.55 else m.group(0), txt)
    if rng.random() < 0.5:
        txt = re.sub(r"\.\s+([A-ZÄÖÜ])", lambda m: " " + m.group(1).lower(), txt, count=2)
    replacements = [
        ("keine ", "kein "),
        ("Blutdruck ", "blutdruck "),
        ("mg/dl", "mg pro dl"),
        ("°C", "Grad"),
        ("Z. n.", "Zustand nach"),
        ("V. a.", "Verdacht auf"),
    ]
    for src, dst in replacements:
        if src in txt and rng.random() < 0.35:
            txt = txt.replace(src, dst, 1)
    return txt.strip()


def build_polish_messages(slot: str, noisy_input: str, clean_target: str) -> list[dict[str, str]]:
    sys_prompt = "\n".join(
        [
            "Du bist ein medizinischer Redaktionsassistent für deutsche Arztbriefe.",
            "Aufgabe: Korrigiere ausschließlich Grammatik, Artikel/Kasus, Zeichensetzung und offensichtliche Spracherkennungsfehler im gegebenen Abschnitt.",
            "STRENGE REGELN:",
            "- Erfinde KEINE neuen Befunde, Zahlen, Dosierungen, Diagnosen oder Medikamente.",
            "- Lasse KEINE Zahlen, Dosierungen, Wirkstoffe oder Verneinungen (kein, keine, ohne, Ausschluss, unauffällig) weg.",
            "- Gib NUR den fertigen Abschnittstext ohne Überschrift, ohne Einleitung und ohne Kommentar aus.",
        ]
    )
    user_prompt = f"Abschnitt: {slot}\nEingabe:\n{noisy_input.strip()}\n\nAusgabe ({slot}):"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": clean_target.strip()},
    ]


# ---------------------------------------------------------------------------
# 4. Main Builder
# ---------------------------------------------------------------------------

def build_slot_datasets(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_target_chars: int = 1200,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_path = source_dir / "benchmark_argon4_gold_40.jsonl"
    dual_path = source_dir / "train_argon4_dual_420.jsonl"
    compact_path = source_dir / "train.jsonl"

    gold_rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_case_ids = {str(r.get("case_id", "")) for r in gold_rows if r.get("case_id")}

    # Collect training cases strictly excluding all 40 gold holdout case_ids
    raw_train_cases: list[dict] = []

    if dual_path.exists():
        for l in dual_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("mode") != "direct":
                continue
            cid = str(r.get("case_id", ""))
            if cid in gold_case_ids:
                continue
            u = [m["content"] for m in r["messages"] if m["role"] == "user"][0]
            a = [m["content"] for m in r["messages"] if m["role"] == "assistant"][0]
            cleaned_u = clean_user_notes(u)
            if "thinking_block" in cleaned_u or cleaned_u.lstrip().startswith("{"):
                continue
            raw_train_cases.append({"case_id": cid, "source": "argon4_dual_210", "notes": cleaned_u, "letter": a})

    if compact_path.exists():
        for l in compact_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            cid = str(r.get("case_id", ""))
            if cid in gold_case_ids:
                continue
            u = [m["content"] for m in r["messages"] if m["role"] == "user"][0]
            a = [m["content"] for m in r["messages"] if m["role"] == "assistant"][0]
            cleaned_u = clean_user_notes(u)
            if "thinking_block" in cleaned_u or cleaned_u.lstrip().startswith("{"):
                continue
            raw_train_cases.append({"case_id": cid, "source": "compact_train", "notes": cleaned_u, "letter": a})

    # Split unique training case_ids 90% train / 10% val (leakage-free by case_id)
    unique_train_cids = sorted({c["case_id"] for c in raw_train_cases})
    rng.shuffle(unique_train_cids)
    val_count = max(20, int(len(unique_train_cids) * 0.10))
    val_cids = set(unique_train_cids[:val_count])

    stats: dict = {
        "gold_holdout_cases": len(gold_case_ids),
        "train_pool_letters": len(raw_train_cases),
        "train_unique_cases": len(unique_train_cids) - len(val_cids),
        "val_unique_cases": len(val_cids),
        "leakage_train_vs_gold": 0,
        "leakage_val_vs_gold": 0,
        "draft_kept": Counter(),
        "draft_rejected_hallucination": Counter(),
        "draft_rejected_length": Counter(),
        "polish_kept": Counter(),
        "gold_slots": Counter(),
    }

    train_records: list[dict] = []
    val_records: list[dict] = []

    for case in raw_train_cases:
        sections = parse_letter_sections(case["letter"])
        bucket = val_records if case["case_id"] in val_cids else train_records

        for slot, target in sections.items():
            if len(target) < 25:
                continue
            if len(target) > max_target_chars:
                # Try taking first 1-2 clean paragraphs if still cohesive
                paras = [p.strip() for p in re.split(r"\n{2,}", target) if p.strip()]
                if paras and 40 <= len(paras[0]) <= max_target_chars:
                    target = paras[0]
                else:
                    stats["draft_rejected_length"][slot] += 1
                    continue

            note_slice = extract_relevant_note_slice(case["notes"], slot)
            audit = audit_slot_pair(note_slice, target)

            # Strict Fact-Guard filter: allow at most 0 hallucinated drugs and <=1 minor numeric diff
            # (or 0 unsupported numbers for strict zero-hallucination clinical slots)
            strict_ok = (
                len(audit["unsupported_drugs"]) == 0
                and len(audit["unsupported_numbers"]) == 0
            )

            if strict_ok:
                bucket.append(
                    {
                        "case_id": case["case_id"],
                        "source": case["source"],
                        "task": "draft",
                        "slot": slot,
                        "input_text": note_slice,
                        "target_text": target,
                        "messages": build_draft_messages(slot, note_slice, target),
                    }
                )
                stats["draft_kept"][slot] += 1
            else:
                stats["draft_rejected_hallucination"][slot] += 1

            # Also build clean polish/STT-repair pairs from high-quality clinical sections (guaranteed 0% hallucination)
            if slot in ("Anamnese", "Befund", "Verlauf", "Procedere") and 50 <= len(target) <= 850:
                noisy = corrupt_for_polish_task(target, rng)
                if noisy != target:
                    bucket.append(
                        {
                            "case_id": case["case_id"],
                            "source": case["source"],
                            "task": "polish",
                            "slot": slot,
                            "input_text": noisy,
                            "target_text": target,
                            "messages": build_polish_messages(slot, noisy, target),
                        }
                    )
                    stats["polish_kept"][slot] += 1

    # Build strictly isolated 40-case Gold Holdout benchmark slots
    gold_records: list[dict] = []
    for r in gold_rows:
        cid = str(r.get("case_id", ""))
        notes = clean_user_notes(
            r.get("input_notes")
            or [m["content"] for m in r.get("messages", []) if m["role"] == "user"][0]
        )
        letter = r.get("argon_gold_brief") or [m["content"] for m in r.get("messages", []) if m["role"] == "assistant"][0]
        sections = parse_letter_sections(letter)
        for slot in ("Anamnese", "Befund", "Verlauf", "Procedere", "Diagnosen", "Medikation"):
            target = sections.get(slot, "").strip()
            if not target:
                continue
            if len(target) > max_target_chars:
                paras = [p.strip() for p in re.split(r"\n{2,}", target) if p.strip()]
                target = paras[0] if paras else target[:max_target_chars]
            note_slice = extract_relevant_note_slice(notes, slot)
            gold_records.append(
                {
                    "case_id": cid,
                    "task": "draft",
                    "slot": slot,
                    "input_text": note_slice,
                    "target_text": target,
                    "messages": build_draft_messages(slot, note_slice, target),
                }
            )
            stats["gold_slots"][slot] += 1

    # Final leakage assertions
    train_cids_final = {r["case_id"] for r in train_records}
    val_cids_final = {r["case_id"] for r in val_records}
    assert train_cids_final.isdisjoint(gold_case_ids), "LEAKAGE: train overlaps gold40!"
    assert val_cids_final.isdisjoint(gold_case_ids), "LEAKAGE: val overlaps gold40!"
    assert train_cids_final.isdisjoint(val_cids_final), "LEAKAGE: train overlaps val!"

    rng.shuffle(train_records)

    def write_jsonl(path: Path, items: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train_slots.jsonl", train_records)
    write_jsonl(out_dir / "val_slots.jsonl", val_records)
    write_jsonl(out_dir / "gold_test_slots.jsonl", gold_records)

    summary = {
        "train_records": len(train_records),
        "val_records": len(val_records),
        "gold_test_records": len(gold_records),
        "gold_holdout_cases": stats["gold_holdout_cases"],
        "train_unique_cases": len(train_cids_final),
        "val_unique_cases": len(val_cids_final),
        "leakage_train_vs_gold": 0,
        "leakage_val_vs_gold": 0,
        "draft_kept": dict(stats["draft_kept"]),
        "draft_rejected_hallucination": dict(stats["draft_rejected_hallucination"]),
        "draft_rejected_length": dict(stats["draft_rejected_length"]),
        "polish_kept": dict(stats["polish_kept"]),
        "gold_slots": dict(stats["gold_slots"]),
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leakage-free German Arztbrief slot dataset.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    summary = build_slot_datasets(args.source_dir, args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
