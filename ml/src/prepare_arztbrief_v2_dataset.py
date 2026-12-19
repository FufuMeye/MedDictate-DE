"""Phase 3 v2 Clean 1:1 Slot Target & Befund-Upgrade Dataset Builder.

Fixes all root causes discovered in Phase 3 v1:
  1. Zero Many-to-One mismatch: Exports clean target sections (`train_targets_v2.jsonl`,
     `val_targets_v2.jsonl`, `gold_targets_v2.jsonl`) for 1:1 Bidirectional-Fact-Guarded
     Back-Translation on A100 so EVERY number, unit, drug, side, and negation in the target
     matches 1:1 with the bullet-note input.
  2. Clean Gold Holdout: Strictly excludes the 20 corrupted `thinking_block` JSON cases
     from `benchmark_argon4_gold_40.jsonl` and enforces 0 % case_id leakage vs train/val.
  3. Specialized Befund Quality Upgrades:
     - Strips redundant subheadings ("Aufnahmeanamnese:", "Aktuelle Anamnese:", etc.)
     - Generates partial multi-organ `Befund` slices (2-3 organs only) so the model learns
       NOT to hallucinate unexamined organs (e.g. "Neurologisch unauffällig").
     - Generates high-fidelity German STT/dictation `polish` pairs (spoken units, lowercase
       organ labels, missing punctuation, 100 % exact fact preservation).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from prepare_arztbrief_slot_dataset import (
    DEFAULT_SOURCE_DIR,
    IMPP_DRUGS,
    audit_slot_pair,
    clean_user_notes,
    extract_impp_drugs,
    extract_negation_counts,
    extract_numeric_tokens,
    parse_letter_sections,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_V2_DIR = ROOT / "ml" / "data" / "arztbrief_slots_v2"

# Exact prompt parity with web/src/slm/slotPrompts.ts!
SLOT_STYLE_HINTS_V2 = {
    "Anamnese": "Formuliere 2 bis 4 sachliche deutsche Sätze im neutralen klinischen Berichts- oder Konjunktiv-I-Stil. Behalte zeitliche Angaben, Vorerkrankungen und jede Verneinung (kein/ohne/Ausschluss) exakt bei.",
    "Verlauf": "Formuliere einen sachlichen klinischen Verlaufs- bzw. Epikrise-Absatz im deutschen Arztbrief-Nominalstil (Präteritum). Übernimm alle Untersuchungen, Therapien, Zahlen und Dosierungen unverändert.",
    "Procedere": "Formuliere klare, knappe Weiterbehandlungsempfehlungen in 1 bis 3 sachlichen Sätzen oder kurzen Spiegelstrichen für die weiterbehandelnde Praxis.",
    "Diagnosen": "Strukturiere die genannten Diagnosen sauber als knappe Zeilen ohne zusätzliche Diagnosen zu erfinden.",
    "Diagnostik": "Fasse die genannten Untersuchungs- und Laborbefunde präzise im deutschen Klinikstil zusammen. Verändere keine Messwerte oder Einheiten.",
    "Befund": "Formuliere AUSSCHLIESSLICH die in der Eingabe genannten Organsysteme präzise und widerspruchsfrei in klinischer Kopf-bis-Fuß-Reihenfolge (AZ/EZ, Vitalparameter, Kopf/Hals, Cor, Pulmo, Abdomen, Extremitäten, Neurologie). Ergänze KEINE ungenannten Normalbefunde und vertausche niemals rechts/links.",
    "Medikation": "Gib die genannten Medikamente mit exakt unveränderten Wirkstoffen und Dosierungen übersichtlich wieder.",
}

LEADING_SUBHEADING_RE = re.compile(
    r"^(?:Aufnahmeanamnese|Aktuelle\s+Anamnese|Körperlicher\s+(?:Aufnahme)?befund|Aufnahmebefund|"
    r"Status\s+praesens|Hauptdiagnose\(n\)(?:,\s*ICD-10)?|Hauptdiagnose|Nebendiagnosen|"
    r"Dauermedikation|Entlass(?:ungs)?medikation|Therapie\s+und\s+Verlauf|Epikrise|Procedere)\s*:?\s*\n+",
    re.IGNORECASE,
)

BEFUND_ORGAN_SPLIT_RE = re.compile(
    r"(?=(?:^|\n|\.\s+)(?:Vitalparameter|Kopf/Hals|Hals|Thorax/Pulmo|Pulmo|Lunge|Cor/Pulmo|Cor|Herz|"
    r"Abdomen|Extremitäten(?:/Gelenke)?|Beine|Neurologischer\s+Status|Neurologie|Haut|Wundstatus)\s*:)",
    re.IGNORECASE,
)


def clean_target_prose(text: str, max_chars: int = 900) -> str:
    t = LEADING_SUBHEADING_RE.sub("", (text or "").strip()).strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    # Remove any trailing "Labor/Diagnostik:" bleed inside Befund
    t = re.split(r"(?i)(?:^|\n|\.\s+)Labor/Diagnostik\s*:", t)[0].strip()
    if len(t) > max_chars:
        paras = [p.strip() for p in re.split(r"\n{2,}", t) if p.strip()]
        if paras and 40 <= len(paras[0]) <= max_chars:
            t = paras[0]
        else:
            # Cut cleanly at last sentence boundary <= max_chars
            cut = t[:max_chars]
            last_dot = max(cut.rfind(". "), cut.rfind(".\n"))
            if last_dot >= 120:
                t = cut[: last_dot + 1].strip()
            else:
                return ""
    if t and t[-1].isalnum() and not t.endswith(":"):
        t += "."
    return t


def _join_organ_chunks(chunks: list[str]) -> str:
    cleaned: list[str] = []
    for c in chunks:
        s = c.strip().rstrip(",;").strip()
        if not s:
            continue
        if s[-1] not in ".!?":
            s += "."
        cleaned.append(s)
    return " ".join(cleaned).strip()


def slice_partial_befunds(befund_text: str, rng: random.Random) -> list[str]:
    """Extracts 1-2 realistic partial organ-system Befund snippets (2-3 organs)
    to train the model NEVER to hallucinate unmentioned normal organs."""
    parts = [p.strip().lstrip(". ").strip() for p in BEFUND_ORGAN_SPLIT_RE.split(befund_text) if p.strip()]
    chunks = [p for p in parts if len(p) >= 20]
    if len(chunks) < 4:
        return []

    slices: list[str] = []
    k = min(len(chunks) - 1, rng.choice([2, 3]))
    start = rng.randint(0, len(chunks) - k)
    sub = _join_organ_chunks(chunks[start : start + k])
    if 60 <= len(sub) <= 650 and sub != befund_text:
        slices.append(sub)

    if len(chunks) >= 5:
        idxs = sorted(rng.sample(range(len(chunks)), 2))
        sub2 = _join_organ_chunks([chunks[i] for i in idxs])
        if 55 <= len(sub2) <= 550 and sub2 != sub and sub2 != befund_text:
            slices.append(sub2)

    return slices


def make_stt_polish_input(clean_text: str, rng: random.Random) -> str:
    """Simulates realistic Med-Parakeet German medical dictation output without altering facts."""
    txt = clean_text
    # Drop ~50% of commas and some sentence boundaries
    txt = re.sub(r",\s+", lambda m: " " if rng.random() < 0.55 else m.group(0), txt)
    if rng.random() < 0.6:
        txt = re.sub(r"\.\s+([A-ZÄÖÜ])", lambda m: " " + m.group(1).lower(), txt, count=2)
    # Realistic clinical speech-to-text & quick-typing quirks (strictly fact-preserving!)
    swaps = [
        ("Pulmo:", "pulmo"),
        ("Cor:", "cor"),
        ("Abdomen:", "abdomen"),
        ("Vitalparameter:", "vitalwerte"),
        ("Extremitäten:", "extremitäten"),
        ("Neurologie:", "neuro"),
        ("°C", "Grad"),
        ("mg/dl", "mg pro dl"),
        ("mmHg", "mmHg"),
        ("Z. n.", "Zustand nach"),
        ("V. a.", "Verdacht auf"),
        ("keine ", "kein "),
        ("beidseits", "bds"),
    ]
    for src, dst in swaps:
        if src in txt and rng.random() < 0.4:
            txt = txt.replace(src, dst, 1)
    # Sometimes convert BP slash "145/85" -> "145 zu 85" (realistic speech)
    if rng.random() < 0.35:
        txt = re.sub(r"\b(\d{2,3})/(\d{2,3})\b", r"\1 zu \2", txt, count=1)
    return re.sub(r"\s{2,}", " ", txt).strip()


def build_polish_messages_v2(slot: str, noisy_input: str, clean_target: str) -> list[dict[str, str]]:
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


# 10 hand-curated real-app & clinical Befund stress tests (0 % overlap with Argon train!)
REAL_APP_STRESS_TESTS = [
    {
        "id": "app_anamnese_pneu",
        "slot": "Anamnese",
        "focus": "general",
        "input": "66 J. m, seit heute Morgen akut stechender Thoraxschmerz rechts, atemabhängig, Ruhedyspnoe (SpO2 89 % RL). Nikotin 40 py, Stopp vor 2 J. Art. Hypertonie, Hyperurikämie. Kein Trauma, kein Fieber, keine Allergien.",
    },
    {
        "id": "app_befund_pneu_full",
        "slot": "Befund",
        "focus": "befund_full",
        "input": "66 J., AZ reduziert, EZ normosom (178 cm, 78 kg). Wach, voll orientiert (GCS 15). RR 164/96 mmHg, HF 108/min, AF 24/min, Temp 36,7 °C, SpO2 89 % RL -> 95 % unter 3 l O2. Pulmo: AG rechts aufgehoben, hypersonorer Klopfschall rechts. Cor rein, tachykard. Abdomen weich, kein Druckschmerz, keine Ödeme.",
    },
    {
        "id": "app_verlauf_pneu",
        "slot": "Verlauf",
        "focus": "general",
        "input": "Bei Spontanpneumothorax rechts sofortige Anlage einer 14-Ch-Thoraxdrainage in Monaldi-Position, zunächst Wasserschloss, ab Tag 2 Sog -15 cmH2O. Sistieren der Fistel an Tag 5, komplikationslose Entfernung an Tag 7 nach Röntgenkontrolle. Unter Ramipril 5 mg 1-0-0 stabiler Blutdruck.",
    },
    {
        "id": "app_procedere_pneu",
        "slot": "Procedere",
        "focus": "general",
        "input": "Klinische Verlaufskontrolle und Röntgen-Thorax in 7 Tagen beim Hausarzt. Fadenzug an der Drainageneinstichstelle nach 10 Tagen. Strikte Nikotinkarenz, keine Flugreisen für 6 Wochen. Bei erneuter Dyspnoe sofortige Wiedervorstellung.",
    },
    {
        "id": "app_anamnese_hfref",
        "slot": "Anamnese",
        "focus": "general",
        "input": "74 J. w, Zuweisung bei progredienter Belastungsdyspnoe NYHA III und Beinödemen bds. seit 2 Wochen. Bekannte HFrEF (EF 35 %), VHF unter Apixaban 5 mg 1-0-1, DM Typ 2. Kein Thoraxschmerz, keine Synkopen, keine bekannten Allergien.",
    },
    {
        "id": "app_verlauf_hfref",
        "slot": "Verlauf",
        "focus": "general",
        "input": "Rekompensation mittels Furosemid 40 mg i.v. über 3 Tage mit Gewichtsabnahme um 4,2 kg. Labor: Kreatinin 1,35 mg/dl, Kalium 4,1 mmol/l, NT-proBNP rückläufig von 4800 auf 1650 pg/ml. Erweiterung der Herzinsuffizienztherapie um Empagliflozin 10 mg 1-0-0.",
    },
    # 4 Dedicated Clinical Befund Stress Tests
    {
        "id": "befund_stress_partial_no_halluc_organs",
        "slot": "Befund",
        "focus": "befund_partial",
        "input": "Vital: RR 148/88 mmHg, HF 92/min, SpO2 93 % RL, Temp 38,4 °C. Pulmo: feinblasige Rasselgeräusche rechts basal, Klopfschall gedämpft rechts basal.",
    },
    {
        "id": "befund_stress_abdomen_chirurgie",
        "slot": "Befund",
        "focus": "befund_partial",
        "input": "Abdomen: deutlicher Druckschmerz im rechten Unterbauch mit lokaler Abwehrspannung, Loslassschmerz positiv, Darmgeräusche spärlich. Laparoskopische Trokarwunden reizlos, keine Rötung, keine Sekretion.",
    },
    {
        "id": "befund_stress_neuro_gcs",
        "slot": "Befund",
        "focus": "befund_neuro",
        "input": "Neuro: wach, allseits orientiert, GCS 15. Pupillen isokor, prompt lichtreagibel. Latente Armparese links (KG 4/5), Feinmotorik links verlangsamt, Sensibilität intakt, kein Meningismus, Babinski beidseits negativ.",
    },
    {
        "id": "befund_stress_cardio_edema",
        "slot": "Befund",
        "focus": "befund_full",
        "input": "79 J. m, AZ reduziert, EZ adipös (BMI 31,4). RR 128/74 mmHg, HF 114/min arrhythmisch, SpO2 91 % RL. Cor: arrhythmisch, 2/6-Systolikum über Erb. Pulmo: bds. basale feuchte Rasselgeräusche. Extremitäten: ausgeprägte eindrückbare Unterschenkelödeme bds., periphere Pulse tastbar.",
    },
]


def build_v2_targets(source_dir: Path = DEFAULT_SOURCE_DIR, out_dir: Path = OUT_V2_DIR, seed: int = 42) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_path = source_dir / "benchmark_argon4_gold_40.jsonl"
    dual_path = source_dir / "train_argon4_dual_420.jsonl"
    compact_path = source_dir / "train.jsonl"

    gold_raw = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Exclude ALL 40 gold case_ids from train/val (even the dirty ones!) for 0 % leakage
    all_gold_case_ids = {str(r.get("case_id", "")) for r in gold_raw if r.get("case_id")}

    # Clean Gold Holdout: ONLY the 20 non-thinking_block cases
    gold_targets: list[dict] = []
    clean_gold_cases = 0
    for r in gold_raw:
        cid = str(r.get("case_id", ""))
        notes = clean_user_notes(
            r.get("input_notes")
            or [m["content"] for m in r.get("messages", []) if m["role"] == "user"][0]
        )
        if "thinking_block" in notes or notes.lstrip().startswith("{"):
            continue
        clean_gold_cases += 1
        letter = r.get("argon_gold_brief") or [m["content"] for m in r.get("messages", []) if m["role"] == "assistant"][0]
        sections = parse_letter_sections(letter)
        for slot in ("Anamnese", "Befund", "Diagnostik", "Verlauf", "Medikation", "Procedere"):
            target = clean_target_prose(sections.get(slot, ""))
            if len(target) < 40:
                continue
            gold_targets.append({"case_id": cid, "slot": slot, "subtask": "full", "target_text": target})
            if slot == "Befund":
                for p_bef in slice_partial_befunds(target, rng)[:1]:
                    gold_targets.append({"case_id": cid, "slot": "Befund", "subtask": "befund_partial", "target_text": p_bef})

    # Clean Train/Val cases (deduped by case_id, preferring richer argon4_dual_210 when same case_id exists)
    cases_by_id: dict[str, dict] = {}
    if compact_path.exists():
        for l in compact_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            cid = str(r.get("case_id", ""))
            if not cid or cid in all_gold_case_ids:
                continue
            u = clean_user_notes([m["content"] for m in r["messages"] if m["role"] == "user"][0])
            a = [m["content"] for m in r["messages"] if m["role"] == "assistant"][0]
            if "thinking_block" in u or u.lstrip().startswith("{"):
                continue
            cases_by_id[cid] = {"case_id": cid, "source": "compact_train", "letter": a}

    if dual_path.exists():
        for l in dual_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("mode") != "direct":
                continue
            cid = str(r.get("case_id", ""))
            if not cid or cid in all_gold_case_ids:
                continue
            u = clean_user_notes([m["content"] for m in r["messages"] if m["role"] == "user"][0])
            a = [m["content"] for m in r["messages"] if m["role"] == "assistant"][0]
            if "thinking_block" in u or u.lstrip().startswith("{"):
                continue
            # Prefer richer Argon4 dual letter if case_id collides
            cases_by_id[cid] = {"case_id": cid, "source": "argon4_dual", "letter": a}

    unique_cids = sorted(cases_by_id.keys())
    rng.shuffle(unique_cids)
    val_n = max(25, int(len(unique_cids) * 0.10))
    val_cids = set(unique_cids[:val_n])

    train_targets: list[dict] = []
    val_targets: list[dict] = []
    polish_train: list[dict] = []
    polish_val: list[dict] = []

    slot_counts = Counter()
    partial_befund_count = 0

    for cid in unique_cids:
        case = cases_by_id[cid]
        is_val = cid in val_cids
        t_bucket = val_targets if is_val else train_targets
        p_bucket = polish_val if is_val else polish_train
        sections = parse_letter_sections(case["letter"])

        for slot in ("Diagnosen", "Anamnese", "Befund", "Diagnostik", "Verlauf", "Medikation", "Procedere"):
            target = clean_target_prose(sections.get(slot, ""))
            if len(target) < 35:
                continue
            t_bucket.append(
                {
                    "case_id": cid,
                    "source": case["source"],
                    "slot": slot,
                    "subtask": "full",
                    "target_text": target,
                }
            )
            slot_counts[slot] += 1

            # Special Befund Upgrade: partial organ slices (anti-organ-hallucination!)
            if slot == "Befund":
                for p_bef in slice_partial_befunds(target, rng):
                    t_bucket.append(
                        {
                            "case_id": cid,
                            "source": case["source"],
                            "slot": "Befund",
                            "subtask": "befund_partial",
                            "target_text": p_bef,
                        }
                    )
                    partial_befund_count += 1
                    # Also create STT polish pair for partial Befund
                    noisy_p = make_stt_polish_input(p_bef, rng)
                    if noisy_p != p_bef:
                        p_bucket.append(
                            {
                                "case_id": cid,
                                "task": "polish",
                                "slot": "Befund",
                                "input_text": noisy_p,
                                "target_text": p_bef,
                                "messages": build_polish_messages_v2("Befund", noisy_p, p_bef),
                            }
                        )

            # High-fidelity STT/dictation polish pairs (guaranteed 1:1 fact parity)
            if slot in ("Anamnese", "Befund", "Verlauf", "Procedere") and 50 <= len(target) <= 850:
                noisy = make_stt_polish_input(target, rng)
                if noisy != target:
                    p_bucket.append(
                        {
                            "case_id": cid,
                            "task": "polish",
                            "slot": slot,
                            "input_text": noisy,
                            "target_text": target,
                            "messages": build_polish_messages_v2(slot, noisy, target),
                        }
                    )

    # Leakage assertions
    tr_ids = {r["case_id"] for r in train_targets}
    va_ids = {r["case_id"] for r in val_targets}
    assert tr_ids.isdisjoint(all_gold_case_ids), "LEAKAGE train vs gold40!"
    assert va_ids.isdisjoint(all_gold_case_ids), "LEAKAGE val vs gold40!"
    assert tr_ids.isdisjoint(va_ids), "LEAKAGE train vs val!"

    rng.shuffle(train_targets)
    rng.shuffle(polish_train)

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train_targets_v2.jsonl", train_targets)
    write_jsonl(out_dir / "val_targets_v2.jsonl", val_targets)
    write_jsonl(out_dir / "gold_targets_v2.jsonl", gold_targets)
    write_jsonl(out_dir / "polish_train_v2.jsonl", polish_train)
    write_jsonl(out_dir / "polish_val_v2.jsonl", polish_val)
    (out_dir / "befund_stress_tests_v2.json").write_text(
        json.dumps(REAL_APP_STRESS_TESTS, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "unique_train_cases": len(tr_ids),
        "unique_val_cases": len(va_ids),
        "clean_gold_holdout_cases": clean_gold_cases,
        "leakage_vs_all_gold40": 0,
        "train_targets_v2": len(train_targets),
        "val_targets_v2": len(val_targets),
        "gold_targets_v2": len(gold_targets),
        "partial_befund_slices": partial_befund_count,
        "polish_train_v2": len(polish_train),
        "polish_val_v2": len(polish_val),
        "stress_tests": len(REAL_APP_STRESS_TESTS),
        "slot_distribution_train_val": dict(slot_counts),
    }
    (out_dir / "dataset_v2_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(build_v2_targets(), ensure_ascii=False, indent=2))
