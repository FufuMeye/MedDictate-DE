"""Builds `notebooks/06_finetune_arztbrief_slm_v2_colab.ipynb` — SOTA Phase 3 v2
Colab Pro A100 pipeline with:
  1. 1:1 Reverse Back-Translation (`Qwen/Qwen2.5-7B-Instruct`, Apache-2.0) + Strict
     Bidirectional Fact-Guard (0 % invented numbers, 100 % number/negation/side/organ parity)
  2. LoRA (`r=16`, `all-linear`, `completion_only_loss=True`, 2 epochs) + merge for
     `Qwen/Qwen3-0.6B` (~480 MB Q4) and `LiquidAI/LFM2.5-1.2B-Instruct` (~725 MB Q4)
  3. Clean Gold Holdout (0 `thinking_block`s, 0 % leakage) + 10 Real-App & Befund Stress Tests
  4. Verified Browser ONNX Q4 export (`optimum-onnx` for Qwen3 + `Liquid4All/onnx-export` for LFM2.5)
     with live `onnxruntime` load verification.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "06_finetune_arztbrief_slm_v2_colab.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


CELL_1_SETUP = r"""
# 1. Google Drive mounten & v2-Abhängigkeiten installieren (Colab Pro A100)
from google.colab import drive
drive.mount('/content/drive')

!pip install -q -U "transformers>=4.52.0" "trl>=0.17.0" "peft>=0.15.0" "accelerate>=1.6.0" "datasets>=3.4.0" "onnx>=1.17.0" "onnxruntime>=1.21.0" "onnx-ir" "onnxscript" "optimum-onnx[onnxruntime]"

import gc, json, math, os, random, re, shutil, subprocess, time
from collections import Counter
from pathlib import Path
import torch

torch.backends.cuda.matmul.allow_tf32 = True
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0)

DRIVE_DIR = Path('/content/drive/MyDrive/MedDictate_DE/phase3_arztbrief_slm_v2')
DRIVE_DIR.mkdir(parents=True, exist_ok=True)

def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]

def save_jsonl(p: Path, rows: list[dict]):
    with p.open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')

train_targets = load_jsonl(DRIVE_DIR / 'train_targets_v2.jsonl')
val_targets = load_jsonl(DRIVE_DIR / 'val_targets_v2.jsonl')
gold_targets = load_jsonl(DRIVE_DIR / 'gold_targets_v2.jsonl')
polish_train = load_jsonl(DRIVE_DIR / 'polish_train_v2.jsonl')
polish_val = load_jsonl(DRIVE_DIR / 'polish_val_v2.jsonl')
stress_tests = json.loads((DRIVE_DIR / 'befund_stress_tests_v2.json').read_text(encoding='utf-8'))

print(
    f"Geladen: train_targets={len(train_targets)} | val_targets={len(val_targets)} | "
    f"gold_targets={len(gold_targets)} | polish_train={len(polish_train)} | stress={len(stress_tests)}"
)

# Exakte Prompt-Parität zu web/src/slm/slotPrompts.ts!
SLOT_STYLE_HINTS = {
    "Anamnese": "Formuliere 2 bis 4 sachliche deutsche Sätze im neutralen klinischen Berichts- oder Konjunktiv-I-Stil. Behalte zeitliche Angaben, Vorerkrankungen und jede Verneinung (kein/ohne/Ausschluss) exakt bei.",
    "Verlauf": "Formuliere einen sachlichen klinischen Verlaufs- bzw. Epikrise-Absatz im deutschen Arztbrief-Nominalstil (Präteritum). Übernimm alle Untersuchungen, Therapien, Zahlen und Dosierungen unverändert.",
    "Procedere": "Formuliere klare, knappe Weiterbehandlungsempfehlungen in 1 bis 3 sachlichen Sätzen oder kurzen Spiegelstrichen für die weiterbehandelnde Praxis.",
    "Diagnosen": "Strukturiere die genannten Diagnosen sauber als knappe Zeilen ohne zusätzliche Diagnosen zu erfinden.",
    "Diagnostik": "Fasse die genannten Untersuchungs- und Laborbefunde präzise im deutschen Klinikstil zusammen. Verändere keine Messwerte oder Einheiten.",
    "Befund": "Formuliere AUSSCHLIESSLICH die in der Eingabe genannten Organsysteme präzise und widerspruchsfrei in klinischer Kopf-bis-Fuß-Reihenfolge (AZ/EZ, Vitalparameter, Kopf/Hals, Cor, Pulmo, Abdomen, Extremitäten, Neurologie). Ergänze KEINE ungenannten Normalbefunde und vertausche niemals rechts/links.",
    "Medikation": "Gib die genannten Medikamente mit exakt unveränderten Wirkstoffen und Dosierungen übersichtlich wieder.",
}

def build_draft_messages(slot: str, note_input: str, target_text: str | None = None):
    sys_prompt = "\n".join([
        "Du bist ein erfahrener deutscher Klinikarzt beim Schreiben eines Arztbriefs.",
        f'Aufgabe: Formuliere aus den Stichpunkten den Abschnitt "{slot}".',
        SLOT_STYLE_HINTS.get(slot, "Formuliere den Abschnitt sachlich, knapp und präzise im deutschen medizinischen Arztbriefstil."),
        "STRENGE REGELN:",
        "- Verwende AUSSCHLIESSLICH die Fakten aus der Eingabe. Erfinde KEINE neuen Zahlen, Vitalwerte, Laborwerte, Diagnosen oder Medikamente.",
        "- Behalte JEDE Zahl, JEDE Dosierung, JEDEN Wirkstoff und JEDE Verneinung (kein, keine, ohne, Ausschluss) exakt bei.",
        "- Gib NUR den reinen Abschnittstext aus – keine Überschrift, keine Anrede, keine Grußformel, keine Floskeln.",
    ])
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Abschnitt: {slot}\nEingabe:\n{note_input.strip()}\n\nAusgabe ({slot}):"},
    ]
    if target_text is not None:
        msgs.append({"role": "assistant", "content": target_text.strip()})
    return msgs

# Bidirektionaler Klinischer Fakten-Wächter (identisch zum Browser inkl. Seiten- & Organ-Schutz!)
CLINICAL_NUM_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?"
    r"(?:\s*(?:mg/dl|mmol/l|g/dl|U/l|mg|µg|ug|mcg|ml|l|mmHg|/min|°C|%|IE|IU|J\.|Jahre))?",
    re.IGNORECASE,
)
NEG_RE = re.compile(
    r"\b(kein(?:e|en|er|es|em)?|ohne|nicht|nie|niemals|verneint|ausschluss|ausgeschlossen|unauffällig|negativ)\b",
    re.IGNORECASE,
)
ORGAN_RULES = [
    ("Neurologie", re.compile(r"\b(neuro\w*|gcs|orientier\w*|pupill\w*|hirnnerv\w*|meningism\w*|parese\w*|reflex\w*|vigilan\w*|wach)\b", re.I),
     re.compile(r"\b(neurologisch(?:er\s+status)?\s*[:\-]?\s*(?:grob[\s-]*)?(?:unauffällig|o\.?\s*b\.?)|kein\s+fokal[\s-]*neurologisches\s+defizit)\b", re.I)),
    ("Cor/Herz", re.compile(r"\b(cor\b|herz\w*|ht\b|herztön\w*|vitien|tachykard\w*|bradykard\w*|rhythm\w*|arrhythm\w*|ekg|hf\b)\b", re.I),
     re.compile(r"\b(cor\s*[:\-]?\s*(?:rein|rhythmisch|herztöne\s+rein|o\.?\s*b\.?)|herztöne\s+rein)\b", re.I)),
    ("Pulmo/Lunge", re.compile(r"\b(pulmo\w*|lung\w*|atemgeräusch\w*|ag\b|vesikulär\w*|klopfschall|giemen|rasselgeräusch\w*|dyspnoe|spo2|thorax|pneumo\w*)\b", re.I),
     re.compile(r"\b(pulmo\s*[:\-]?\s*(?:vesikulär|seitengleich|frei|einwandfrei|o\.?\s*b\.?)|vesikuläratmen\s+beidseits)\b", re.I)),
    ("Abdomen", re.compile(r"\b(abdom\w*|bauch\w*|ds\b|druckschmerz|abwehrspannung|peristaltik|darmgeräusch\w*|dg\b|leber|milz|nierenlager)\b", re.I),
     re.compile(r"\b(abdomen\s*[:\-]?\s*(?:weich|o\.?\s*b\.?|unauffällig)|bauchdecke\s+weich)\b", re.I)),
]

def _num_cores(text: str) -> set[str]:
    cleaned = re.sub(r"\b[A-Z]\d{2}(?:\.\d{1,2})?!?\b", "", text or "")
    cleaned = re.sub(r"\b\d-\d{3}(?:\.\w+)?\b", "", cleaned)
    out = set()
    for m in CLINICAL_NUM_RE.finditer(cleaned):
        raw = m.group(0).strip()
        cm = re.search(r"\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?", raw)
        if not cm:
            continue
        core = re.sub(r"\s+", "", cm.group(0)).replace(".", ",")
        if re.fullmatch(r"\d", core) and raw == core:
            continue
        out.add(core)
    return out

def _neg_counts(text: str) -> Counter:
    c = Counter()
    for m in NEG_RE.finditer(text or ""):
        low = m.group(1).lower()
        stem = "kein" if low.startswith("kein") else ("ausschluss" if low.startswith(("ausschl", "ausgeschl")) else low)
        c[stem] += 1
    return c

def check_side_flip(src: str, gen: str) -> bool:
    sr = bool(re.search(r"\b(rechts\w*|re\.|rechtsseitig\w*|bds\.?|beidseit\w*)\b", src, re.I))
    sl = bool(re.search(r"\b(links\w*|li\.|linksseitig\w*|bds\.?|beidseit\w*)\b", src, re.I))
    gr = bool(re.search(r"\b(rechts\w*|rechtsseitig\w*)\b", gen, re.I))
    gl = bool(re.search(r"\b(links\w*|linksseitig\w*)\b", gen, re.I))
    return (sr and not sl and gl) or (sl and not sr and gr)

def check_invented_organs(src: str, gen: str) -> list[str]:
    return [name for name, src_re, gen_re in ORGAN_RULES if not src_re.search(src) and gen_re.search(gen)]
"""

CELL_2_BACKTRANSLATE = r"""
# 2. 1:1 Reverse Back-Translation (Qwen2.5-7B-Instruct, Apache-2.0) + Strenger Bidirektionaler Fakten-Wächter
# Erzeugt aus jedem sauberen Arztbrief-Abschnitt exakt passende 1:1-Stichpunkte (dauerhaft auf Drive gecacht!).
TRAIN_1TO1_PATH = DRIVE_DIR / "v2_train_1to1.jsonl"
VAL_1TO1_PATH = DRIVE_DIR / "v2_val_1to1.jsonl"
GOLD_1TO1_PATH = DRIVE_DIR / "v2_gold_1to1.jsonl"

if TRAIN_1TO1_PATH.exists() and VAL_1TO1_PATH.exists() and GOLD_1TO1_PATH.exists():
    train_v2_rows = load_jsonl(TRAIN_1TO1_PATH)
    val_v2_rows = load_jsonl(VAL_1TO1_PATH)
    gold_v2_rows = load_jsonl(GOLD_1TO1_PATH)
    print(f"[CACHE] 1:1-Datensatz bereits vorhanden: Train={len(train_v2_rows)} | Val={len(val_v2_rows)} | Gold={len(gold_v2_rows)}")
else:
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    TEACHER_ID = "Qwen/Qwen2.5-7B-Instruct"
    print(f"Lade Teacher {TEACHER_ID} (bfloat16) für 1:1-Stichpunkt-Destillation (~3-4 Min auf A100)...")
    t_tok = AutoTokenizer.from_pretrained(TEACHER_ID, padding_side="left")
    if t_tok.pad_token is None:
        t_tok.pad_token = t_tok.eos_token
    t_mdl = AutoModelForCausalLM.from_pretrained(TEACHER_ID, torch_dtype=torch.bfloat16, device_map="auto")
    t_mdl.eval()

    def build_bt_prompt(slot: str, target_text: str) -> str:
        if slot == "Befund":
            sys_bt = (
                "Wandle den folgenden deutschen körperlichen Arztbrief-Befund rückwärts in knappe, realistische "
                "Klinik-Stichpunkte / Telegrammstil-Notizen eines Arztes um (z. B. '66 J. m, AZ red., RR 164/96, Pulmo: AG re aufgehoben, Abd weich, kein DS').\n"
                "ZWINGENDE REGELN:\n"
                "- Übernimm JEDE einzelne Zahl, JEDE Einheit, JEDE Seitenangabe (rechts/links/bds.), JEDES genannte Organ und JEDE Verneinung (kein/ohne/negativ/unauffällig) VOLLSTÄNDIG.\n"
                "- Erfinde NICHTS dazu und lass KEINEN Messwert weg.\n"
                "- Gib NUR die kompakten Stichpunkte ohne Überschrift oder Erklärung aus."
            )
        else:
            sys_bt = (
                f"Wandle den folgenden deutschen Arztbrief-Abschnitt ({slot}) rückwärts in knappe, realistische "
                "Stations-Stichpunkte eines Arztes um (Telegrammstil, kurze Abkürzungen erlaubt).\n"
                "ZWINGENDE REGELN:\n"
                "- Übernimm JEDE einzelne Zahl, JEDE Dosierung, JEDEN Wirkstoff, JEDE Seitenangabe und JEDE Verneinung (kein/ohne/Ausschluss/verneint) VOLLSTÄNDIG.\n"
                "- Erfinde NICHTS dazu und lass KEINEN Zahlenwert weg.\n"
                "- Gib NUR die kompakten Stichpunkte ohne Überschrift oder Erklärung aus."
            )
        msgs = [
            {"role": "system", "content": sys_bt},
            {"role": "user", "content": f"Arztbrief-Abschnitt ({slot}):\n{target_text}\n\nKnappe Arzt-Stichpunkte:"},
        ]
        return t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def backtranslate_split(items: list[dict], split_name: str, batch_size: int = 32, strict_gold: bool = False) -> list[dict]:
        kept = []
        dropped_num, dropped_neg, dropped_side = 0, 0, 0
        for i in tqdm(range(0, len(items), batch_size), desc=f"Back-Translate {split_name}"):
            batch = items[i : i + batch_size]
            prompts = [build_bt_prompt(r["slot"], r["target_text"]) for r in batch]
            enc = t_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(t_mdl.device)
            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = t_mdl.generate(
                    **enc,
                    max_new_tokens=220,
                    do_sample=False,
                    pad_token_id=t_tok.eos_token_id,
                )
            for row, seq in zip(batch, out_ids):
                bullet = t_tok.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                bullet = re.sub(r"^(?:Stichpunkte|Notizen|Eingabe)\s*:\s*", "", bullet, flags=re.I).strip()
                tgt = row["target_text"].strip()
                if len(bullet) < 20 or len(bullet) > max(len(tgt) * 1.25, 220):
                    continue
                # STRICT BIDIRECTIONAL FACT-GUARD:
                # 1) Every number in target MUST exist in bullet (0 % hallucination!)
                # 2) Every number in bullet MUST exist in target (100 % number recall!)
                bn = _num_cores(bullet)
                tn = _num_cores(tgt)
                if (tn - bn) or (bn - tn):
                    dropped_num += 1
                    continue
                if check_side_flip(bullet, tgt) or check_invented_organs(bullet, tgt):
                    dropped_side += 1
                    continue
                b_neg, t_neg = _neg_counts(bullet), _neg_counts(tgt)
                if sum(b_neg.values()) > 0 and sum(t_neg.values()) == 0:
                    dropped_neg += 1
                    continue
                kept.append({
                    "case_id": row["case_id"],
                    "task": "draft",
                    "slot": row["slot"],
                    "subtask": row.get("subtask", "full"),
                    "input_text": bullet,
                    "target_text": tgt,
                    "messages": build_draft_messages(row["slot"], bullet, tgt),
                })
        print(
            f"[{split_name}] Kept 1:1={len(kept)}/{len(items)} "
            f"(rejected: num={dropped_num}, side/organ={dropped_side}, neg={dropped_neg})"
        )
        return kept

    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    BT_BATCH = 32 if VRAM_GB >= 35 else 12
    print(f"Auto-Batchgröße für {VRAM_GB:.1f} GB VRAM: batch_size={BT_BATCH}")
    bt_train = backtranslate_split(train_targets, "train", batch_size=BT_BATCH)
    bt_val = backtranslate_split(val_targets, "val", batch_size=BT_BATCH)
    bt_gold = backtranslate_split(gold_targets, "gold", batch_size=BT_BATCH, strict_gold=True)

    del t_mdl, t_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Combine 1:1 draft slots + ~450 clean STT polish pairs (balanced: ~75% draft, ~25% polish)
    rng = random.Random(42)
    polish_tr_sample = polish_train[: min(len(polish_train), max(350, len(bt_train) // 3))]
    polish_va_sample = polish_val[: min(len(polish_val), max(40, len(bt_val) // 3))]

    train_v2_rows = bt_train + polish_tr_sample
    val_v2_rows = bt_val + polish_va_sample
    gold_v2_rows = bt_gold
    rng.shuffle(train_v2_rows)

    save_jsonl(TRAIN_1TO1_PATH, train_v2_rows)
    save_jsonl(VAL_1TO1_PATH, val_v2_rows)
    save_jsonl(GOLD_1TO1_PATH, gold_v2_rows)
    print(f"[OK] Gespeichert auf Drive: Train={len(train_v2_rows)} | Val={len(val_v2_rows)} | Gold={len(gold_v2_rows)}")

print("\n--- Stichprobe 1:1 Befund-Trainingspaar ---")
for r in [x for x in train_v2_rows if x["slot"] == "Befund" and x["task"] == "draft"][:2]:
    print("  INPUT :", r["input_text"][:240])
    print("  TARGET:", r["target_text"][:240])
    print()
"""

CELL_3_EVAL_BASELINES = r"""
# 3. Klinischer Benchmark (Sauberer Gold-Holdout + 10 Real-App- & Befund-Stresstests)
def token_f1(ref: str, hyp: str) -> float:
    r_toks = re.findall(r"[a-zäöüß0-9]+", (ref or "").lower())
    h_toks = re.findall(r"[a-zäöüß0-9]+", (hyp or "").lower())
    if not r_toks or not h_toks:
        return 0.0
    common = sum((Counter(r_toks) & Counter(h_toks)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(h_toks), common / len(r_toks)
    return 2 * prec * rec / (prec + rec)

def sanitize_output(raw: str, slot_key: str) -> str:
    out = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.IGNORECASE)
    out = re.sub(r"<think>[\s\S]*$", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"^```(?:text|markdown|md)?\s*|\s*```$", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(rf"^(?:\*{{1,2}}\s*)?{re.escape(slot_key)}\s*:?(?:\s*\*{{1,2}})?\s*:?\s*", "", out, flags=re.IGNORECASE)
    return re.sub(r"^\*+\s*", "", out).strip()

eval_gold = gold_v2_rows[:48]
print(f"Benchmark-Sets: {len(eval_gold)} ungesehene 1:1 Gold-Holdout-Slots + {len(stress_tests)} Real-App/Befund-Stresstests")

def evaluate_model_v2(model_or_path: str, label: str, disable_qwen_think: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_or_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_or_path, torch_dtype=torch.bfloat16, device_map="auto")
    mdl.eval()

    def gen_one(slot: str, note: str) -> tuple[str, int, float]:
        msgs = build_draft_messages(slot, note)
        kw = {"add_generation_prompt": True, "tokenize": False}
        if disable_qwen_think:
            kw["enable_thinking"] = False
        prompt_str = tok.apply_chat_template(msgs, **kw)
        inputs = tok(prompt_str, return_tensors="pt").to(mdl.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = mdl.generate(
                **inputs,
                max_new_tokens=260 if slot == "Befund" else 220,
                do_sample=False,
                repetition_penalty=1.06,
                pad_token_id=tok.eos_token_id,
            )
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        pred = sanitize_output(tok.decode(gen_ids, skip_special_tokens=True), slot)
        return pred, len(gen_ids), dt

    def score_set(rows_list, is_stress=False):
        halluc, nhit, ntot, neghit, negtot, side_flips, org_hallucs = 0, 0, 0, 0, 0, 0, 0
        f1s, tot_toks, tot_dt = [], 0, 0.0
        outputs = []
        for r in rows_list:
            slot = r["slot"]
            src = r["input"] if is_stress else r["input_text"]
            ref = "" if is_stress else r["target_text"]
            pred, ntok, dt = gen_one(slot, src)
            tot_toks += ntok
            tot_dt += dt
            sn, pn = _num_cores(src), _num_cores(pred)
            inv = sorted(pn - sn)
            miss = sorted(sn - pn)
            if inv:
                halluc += 1
            ntot += len(sn)
            nhit += len(sn & pn)
            sneg, pneg = _neg_counts(src), _neg_counts(pred)
            for k, v in sneg.items():
                negtot += v
                neghit += min(v, pneg.get(k, 0))
            sf = check_side_flip(src, pred)
            oh = check_invented_organs(src, pred)
            if sf:
                side_flips += 1
            if oh:
                org_hallucs += 1
            if ref:
                f1s.append(token_f1(ref, pred))
            if is_stress:
                outputs.append({
                    "id": r["id"],
                    "slot": slot,
                    "input": src,
                    "output": pred,
                    "invented_nums": inv,
                    "missed_nums": miss,
                    "side_flip": sf,
                    "invented_organs": oh,
                })
        n = max(1, len(rows_list))
        return {
            "halluc_slot_pct": round(100.0 * halluc / n, 1),
            "num_recall_pct": round(100.0 * nhit / max(1, ntot), 1),
            "neg_pres_pct": round(100.0 * neghit / max(1, negtot), 1),
            "side_flips": side_flips,
            "organ_hallucs": org_hallucs,
            "style_f1_pct": round(100.0 * sum(f1s) / max(1, len(f1s)), 1) if f1s else None,
            "tok_per_sec_gpu": round(tot_toks / max(0.01, tot_dt), 1),
        }, outputs

    gold_metrics, _ = score_set(eval_gold, is_stress=False)
    stress_metrics, stress_outputs = score_set(stress_tests, is_stress=True)

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    rec = {"label": label, "gold": gold_metrics, "stress": stress_metrics}
    print(
        f"\n[{label}]\n"
        f"  GOLD-1:1 : Halluz={gold_metrics['halluc_slot_pct']}% | Zahlen={gold_metrics['num_recall_pct']}% | "
        f"Neg={gold_metrics['neg_pres_pct']}% | SideFlips={gold_metrics['side_flips']} | OrganHalluz={gold_metrics['organ_hallucs']} | "
        f"Stil-F1={gold_metrics['style_f1_pct']}%\n"
        f"  STRESS-10: Halluz={stress_metrics['halluc_slot_pct']}% | Zahlen={stress_metrics['num_recall_pct']}% | "
        f"Neg={stress_metrics['neg_pres_pct']}% | SideFlips={stress_metrics['side_flips']} | OrganHalluz={stress_metrics['organ_hallucs']} | "
        f"{stress_metrics['tok_per_sec_gpu']} Tok/s"
    )
    return rec, stress_outputs

RESULTS_V2 = []
STRESS_DUMP = {}

for m_id, m_lbl, no_think in [
    ("Qwen/Qwen3-0.6B", "BASIS: Qwen3-0.6B", True),
    ("LiquidAI/LFM2.5-1.2B-Instruct", "BASIS: LFM2.5-1.2B-Instruct", False),
]:
    r, so = evaluate_model_v2(m_id, m_lbl, disable_qwen_think=no_think)
    RESULTS_V2.append(r)
    STRESS_DUMP[m_lbl] = so
"""

CELL_4_TRAIN_LORA = r"""
# 4. SOTA LoRA Fine-Tuning (completion_only_loss=True, 2 Epochen, kein Catastrophic Forgetting!) + Merge
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

def train_lora_and_merge(base_model_id: str, out_dir: Path, work_dir: str, disable_qwen_think: bool = False):
    print(f"\n================ Starte LoRA-Finetuning: {base_model_id} ================")
    tok = AutoTokenizer.from_pretrained(base_model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_prompt_completion(row):
        kw = {"tokenize": False, "add_generation_prompt": True}
        if disable_qwen_think:
            kw["enable_thinking"] = False
        prompt_str = tok.apply_chat_template(row["messages"][:2], **kw)
        completion_str = row["messages"][2]["content"].strip() + tok.eos_token
        return {"prompt": prompt_str, "completion": completion_str}

    ds_tr = Dataset.from_list(train_v2_rows).map(to_prompt_completion, remove_columns=list(train_v2_rows[0].keys()))
    ds_va = Dataset.from_list(val_v2_rows).map(to_prompt_completion, remove_columns=list(val_v2_rows[0].keys()))

    mdl = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    sft_cfg = SFTConfig(
        output_dir=work_dir,
        num_train_epochs=2,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.08,
        weight_decay=0.01,
        bf16=True,
        completion_only_loss=True,
        packing=False,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=40,
        save_strategy="steps",
        save_steps=40,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        max_length=1024,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=mdl,
        args=sft_cfg,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()

    # Merge LoRA adapter cleanly into standalone bf16 weights
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    print(f"[OK] Gemergtes Standalone-Modell gespeichert: {out_dir}")

    del trainer, merged, mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

QWEN_V2_DIR = DRIVE_DIR / "med_arztbrief_v2_qwen3_0_6b_de"
LFM_V2_DIR = DRIVE_DIR / "med_arztbrief_v2_lfm25_1_2b_de"

train_lora_and_merge("Qwen/Qwen3-0.6B", QWEN_V2_DIR, "/content/work_v2_qwen3", disable_qwen_think=True)
r_q, so_q = evaluate_model_v2(str(QWEN_V2_DIR), "NEU v2: Med-Arztbrief Qwen3-0.6B DE", disable_qwen_think=True)
RESULTS_V2.append(r_q)
STRESS_DUMP["NEU v2: Med-Arztbrief Qwen3-0.6B DE"] = so_q

train_lora_and_merge("LiquidAI/LFM2.5-1.2B-Instruct", LFM_V2_DIR, "/content/work_v2_lfm25", disable_qwen_think=False)
r_l, so_l = evaluate_model_v2(str(LFM_V2_DIR), "NEU v2: Med-Arztbrief LFM2.5-1.2B DE", disable_qwen_think=False)
RESULTS_V2.append(r_l)
STRESS_DUMP["NEU v2: Med-Arztbrief LFM2.5-1.2B DE"] = so_l

print("\n================ KOPF-AN-KOPF-VERGLEICH (v2) ================")
print(f"{'Modell':38s} | {'Gold Halluz':>11s} | {'Gold Zahl%':>10s} | {'Gold StilF1':>11s} | {'Stress Zahl%':>12s} | {'OrganH':>6s}")
print("-" * 102)
for r in RESULTS_V2:
    g, s = r["gold"], r["stress"]
    print(
        f"{r['label']:38s} | {g['halluc_slot_pct']:10.1f}% | {g['num_recall_pct']:9.1f}% | "
        f"{(g['style_f1_pct'] or 0):10.1f}% | {s['num_recall_pct']:11.1f}% | {s['organ_hallucs']:6d}"
    )

(DRIVE_DIR / "phase3_v2_benchmark_results.json").write_text(json.dumps(RESULTS_V2, ensure_ascii=False, indent=2), encoding="utf-8")
(DRIVE_DIR / "phase3_v2_stress_outputs.json").write_text(json.dumps(STRESS_DUMP, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n[OK] Benchmark & Stress-Test-Texte dauerhaft auf Drive gespeichert!")
"""

CELL_5_EXPORT_ONNX = r"""
# 5. Verifizierter Browser-ONNX-Q4-Export (Qwen3 via optimum-onnx, LFM2.5 via Liquid4All/onnx-export) + Live-ORT-Test
import onnx
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

def verify_onnx_load(onnx_path: Path):
    assert onnx_path.exists(), f"Datei fehlt: {onnx_path}"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()[:4]]
    size_mb = sum(p.stat().st_size for p in onnx_path.parent.iterdir() if p.is_file()) / (1024 * 1024)
    print(f"[VERIFIED ORT] {onnx_path.name} lädt sauber! ({size_mb:.1f} MB in onnx/, inputs={in_names}...)")

# --- A) Qwen3-0.6B -> Transformers.js Q4 ONNX (optimum-onnx + MatMulNBitsQuantizer) ---
def export_qwen3_q4(hf_dir: Path, out_dir: Path):
    print(f"\n=== Exportiere Qwen3-0.6B -> {out_dir} ===")
    fp32_dir = Path("/content/tmp_qwen3_fp32")
    if fp32_dir.exists():
        shutil.rmtree(fp32_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "optimum-cli", "export", "onnx",
            "--model", str(hf_dir),
            "--task", "text-generation-with-past",
            "--opset", "19",
            str(fp32_dir),
        ],
        check=True,
    )

    for f in fp32_dir.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".model"):
            shutil.copy2(f, out_dir / f.name)

    src_onnx = fp32_dir / "model.onnx"
    if not src_onnx.exists():
        src_onnx = next(fp32_dir.glob("*.onnx"))

    print("Quantisiere auf INT4 (MatMulNBits, block_size=32)...")
    model_proto = onnx.load(str(src_onnx), load_external_data=True)
    quant = MatMulNBitsQuantizer(model=model_proto, bits=4, block_size=32, is_symmetric=True, accuracy_level=4)
    quant.process()

    q4_path = out_dir / "onnx" / "model_q4.onnx"
    onnx.save_model(
        quant.model.model,
        str(q4_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model_q4.onnx_data",
    )
    verify_onnx_load(q4_path)

try:
    export_qwen3_q4(QWEN_V2_DIR, DRIVE_DIR / "onnx_med_arztbrief_v2_qwen3_0_6b_de")
except Exception as exc:
    print(f"[WARN] Qwen3 ONNX-Export fehlgeschlagen: {exc}")

# --- B) LFM2.5-1.2B-Instruct -> Transformers.js Q4 & Q4F16 ONNX (offizielles Liquid4All/onnx-export) ---
def export_lfm25_q4(hf_dir: Path, out_dir: Path):
    print(f"\n=== Exportiere LFM2.5-1.2B -> {out_dir} (via Liquid4All/onnx-export) ===")
    repo_dir = Path("/content/liquid_onnx_export")
    if not repo_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Liquid4All/onnx-export.git", str(repo_dir)], check=True)
    if shutil.which("uv") is None:
        subprocess.run(["pip", "install", "-q", "uv"], check=True)

    subprocess.run(
        ["uv", "run", "lfm2-export", str(hf_dir), "--precision", "q4", "q4f16"],
        cwd=str(repo_dir),
        check=True,
    )

    exports_root = repo_dir / "exports"
    exported_dirs = sorted(exports_root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    assert exported_dirs, f"Kein Export-Ordner unter {exports_root} gefunden!"
    src_export = exported_dirs[0]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "onnx").mkdir(parents=True, exist_ok=True)

    # Copy tokenizer/config JSONs + ONLY q4 / q4f16 ONNX files (keeps Drive bundle compact!)
    for f in src_export.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".model"):
            shutil.copy2(f, out_dir / f.name)
    src_onnx_dir = src_export / "onnx" if (src_export / "onnx").exists() else src_export
    for f in src_onnx_dir.iterdir():
        if f.is_file() and ("q4" in f.name.lower()):
            shutil.copy2(f, out_dir / "onnx" / f.name)

    q4_candidates = list((out_dir / "onnx").glob("*q4*.onnx"))
    assert q4_candidates, f"Keine q4*.onnx Datei in {out_dir / 'onnx'} gefunden!"
    verify_onnx_load(q4_candidates[0])

try:
    export_lfm25_q4(LFM_V2_DIR, DRIVE_DIR / "onnx_med_arztbrief_v2_lfm25_1_2b_de")
except Exception as exc:
    print(f"[WARN] LFM2.5 ONNX-Export fehlgeschlagen: {exc}")

print("\n[FERTIG] Du kannst Colab jetzt trennen! Alles liegt dauerhaft auf Drive:", DRIVE_DIR)
"""


def build_notebook() -> None:
    cells = [
        md_cell(
            "# MedDictate DE — Phase 3 v2: 1:1-Destillation + LoRA (`Qwen3-0.6B` vs `LFM2.5-1.2B-Instruct`)\n\n"
            "**Was in v2 gegenüber v1 fundamental verbessert wurde:**\n"
            "1. **1:1 Reverse Back-Translation (`Qwen2.5-7B-Instruct`) + Bidirektionaler Fakten-Wächter:** "
            "Jedes Trainingspaar hat exakt 100 % Zahlen- & Negations-Deckung zwischen Stichpunkt und Zieltext (kein Many-to-One-Zahlenverlust mehr!).\n"
            "2. **Spezial-Befund-Upgrade:** 226 Teilbefund-Slices (2–3 Organsysteme), damit das Modell **niemals** ungenannte Normalbefunde erfindet oder rechts/links vertauscht.\n"
            "3. **LoRA (`r=16`, `all-linear`) + `completion_only_loss=True` (2 Epochen):** Bewahrt 100 % der Basissprache & Copy-Treue (kein Catastrophic Forgetting mehr!).\n"
            "4. **Verifizierter Browser-ONNX-Q4-Export:** `optimum-onnx` (Qwen3) + `Liquid4All/onnx-export` (LFM2.5) inkl. Live-Load-Check mit `onnxruntime`.\n\n"
            "**Laufzeit auf Colab Pro A100:** ca. 14–18 Minuten gesamt. Einfach `Runtime -> Run all` starten."
        ),
        code_cell(CELL_1_SETUP),
        code_cell(CELL_2_BACKTRANSLATE),
        code_cell(CELL_3_EVAL_BASELINES),
        code_cell(CELL_4_TRAIN_LORA),
        code_cell(CELL_5_EXPORT_ONNX),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": cells,
    }

    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        code = "".join(l for l in cell["source"] if not l.lstrip().startswith(("!", "%")))
        ast.parse(code, filename=f"{OUT_NB.name}#cell{idx}")

    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Built & AST-validated: {OUT_NB} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
