"""Builds `notebooks/05_finetune_arztbrief_slm_colab.ipynb` — Turnkey Colab Pro A100
notebook for head-to-head SFT distillation, Fact-Guard evaluation on the 40 Holdout
Gold cases, and Browser ONNX Q4/Q4F16 export of `Qwen/Qwen3-0.6B` & `LiquidAI/LFM2-350M`."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "05_finetune_arztbrief_slm_colab.ipynb"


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
# 1. Google Drive mounten & Abhängigkeiten installieren (Colab Pro A100 / L4)
from google.colab import drive
drive.mount('/content/drive')

!pip install -q -U "transformers>=4.52.0" "trl>=0.17.0" "accelerate>=1.6.0" "datasets>=3.4.0" "onnx>=1.17.0" "onnxruntime>=1.21.0" "optimum[onnxruntime]>=1.24.0"

import os, json, re, time, math, gc
from collections import Counter
from pathlib import Path
import torch

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0)

DRIVE_DIR = Path('/content/drive/MyDrive/MedDictate_DE/phase3_arztbrief_slm')
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_PATH = DRIVE_DIR / 'train_slots.jsonl'
VAL_PATH = DRIVE_DIR / 'val_slots.jsonl'
GOLD_PATH = DRIVE_DIR / 'gold_test_slots.jsonl'

assert TRAIN_PATH.exists() and VAL_PATH.exists() and GOLD_PATH.exists(), (
    f"Datensatz nicht gefunden in {DRIVE_DIR}. Bitte train_slots.jsonl, val_slots.jsonl, gold_test_slots.jsonl dort ablegen."
)

train_rows = [json.loads(l) for l in TRAIN_PATH.read_text(encoding='utf-8').splitlines() if l.strip()]
val_rows = [json.loads(l) for l in VAL_PATH.read_text(encoding='utf-8').splitlines() if l.strip()]
gold_rows = [json.loads(l) for l in GOLD_PATH.read_text(encoding='utf-8').splitlines() if l.strip()]

print(f"Geladen: Train={len(train_rows)} Slots | Val={len(val_rows)} Slots | Gold-Holdout={len(gold_rows)} Slots")
"""

CELL_2_EVAL_UTILS = r"""
# 2. Klinischer Fakten-Wächter & Holdout-Benchmark (identisch zum Browser!)
CLINICAL_NUM_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?"
    r"(?:\s*(?:mg/dl|mmol/l|g/dl|U/l|mg|µg|ug|mcg|ml|l|mmHg|/min|°C|%|IE|IU|J\.|Jahre))?",
    re.IGNORECASE,
)
NEG_RE = re.compile(
    r"\b(kein(?:e|en|er|es|em)?|ohne|nicht|nie|niemals|verneint|ausschluss|ausgeschlossen|unauffällig|negativ)\b",
    re.IGNORECASE,
)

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

def token_f1(ref: str, hyp: str) -> float:
    r_toks = re.findall(r"[a-zäöüß0-9]+", (ref or "").lower())
    h_toks = re.findall(r"[a-zäöüß0-9]+", (hyp or "").lower())
    if not r_toks or not h_toks:
        return 0.0
    common = sum((Counter(r_toks) & Counter(h_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(h_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)

def sanitize_output(raw: str, slot_key: str) -> str:
    out = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.IGNORECASE)
    out = re.sub(r"<think>[\s\S]*$", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(r"^```(?:text|markdown|md)?\s*|\s*```$", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(rf"^(?:\*{{1,2}}\s*)?{re.escape(slot_key)}\s*:?(?:\s*\*{{1,2}})?\s*:?\s*", "", out, flags=re.IGNORECASE)
    return re.sub(r"^\*+\s*", "", out).strip()

# Stratifiziertes 48-Slot-Subset aus dem 40-Fälle-Gold-Holdout (Anamnese, Verlauf, Procedere, Befund)
eval_subset = []
for target_slot in ("Anamnese", "Verlauf", "Procedere", "Befund"):
    eval_subset.extend([r for r in gold_rows if r["slot"] == target_slot][:12])
print(f"Benchmark-Holdout-Subset: {len(eval_subset)} Slots aus ungesehenen Gold-40-Fällen")

def evaluate_model(model_or_path: str, label: str, disable_qwen_think: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_or_path)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_or_path, torch_dtype=torch.bfloat16, device_map="auto"
    )
    mdl.eval()

    total_halluc_slots = 0
    num_hits, num_tot = 0, 0
    neg_hits, neg_tot = 0, 0
    f1_scores = []
    tot_tokens = 0
    tot_sec = 0.0
    examples = []

    for idx, row in enumerate(eval_subset):
        msgs = row["messages"][:2]  # system + user
        tpl_kwargs = {"add_generation_prompt": True, "tokenize": False}
        if disable_qwen_think:
            tpl_kwargs["enable_thinking"] = False
        prompt_str = tok.apply_chat_template(msgs, **tpl_kwargs)
        inputs = tok(prompt_str, return_tensors="pt").to(mdl.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = mdl.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tok.eos_token_id,
            )
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        tot_tokens += len(gen_ids)
        tot_sec += dt

        pred = sanitize_output(tok.decode(gen_ids, skip_special_tokens=True), row["slot"])
        src = row["input_text"]
        ref = row["target_text"]

        src_nums = _num_cores(src)
        pred_nums = _num_cores(pred)
        if pred_nums - src_nums:
            total_halluc_slots += 1
        ref_nums_in_src = _num_cores(ref) & src_nums
        num_tot += len(ref_nums_in_src)
        num_hits += len(ref_nums_in_src & pred_nums)

        ref_negs = _neg_counts(ref) & _neg_counts(src)
        pred_negs = _neg_counts(pred)
        for k, v in ref_negs.items():
            neg_tot += v
            neg_hits += min(v, pred_negs.get(k, 0))

        f1_scores.append(token_f1(ref, pred))
        if idx in (0, 12, 24):
            examples.append((row["slot"], src[:180], pred[:260], ref[:260]))

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "label": label,
        "halluc_slot_pct": round(100.0 * total_halluc_slots / max(1, len(eval_subset)), 1),
        "num_recall_pct": round(100.0 * num_hits / max(1, num_tot), 1),
        "neg_pres_pct": round(100.0 * neg_hits / max(1, neg_tot), 1),
        "style_f1_pct": round(100.0 * sum(f1_scores) / max(1, len(f1_scores)), 1),
        "tok_per_sec_gpu": round(tot_tokens / max(0.01, tot_sec), 1),
    }
    print(f"\n[{label}] Halluz.-Slots: {res['halluc_slot_pct']}% | Zahlen-Erhalt: {res['num_recall_pct']}% | Negation: {res['neg_pres_pct']}% | Stil-F1: {res['style_f1_pct']}% | {res['tok_per_sec_gpu']} Tok/s")
    for slot, s_in, s_pred, s_ref in examples:
        print(f"  [{slot}] PRED: {s_pred}")
    return res

RESULTS = []
RESULTS.append(evaluate_model("Qwen/Qwen3-0.6B", "BASIS: Qwen3-0.6B (untrainiert)", disable_qwen_think=True))
RESULTS.append(evaluate_model("LiquidAI/LFM2-350M", "BASIS: LFM2-350M (untrainiert)", disable_qwen_think=False))
"""

CELL_3_TRAIN_QWEN = r"""
# 3. Full-Finetuning Modell 1: Qwen/Qwen3-0.6B (Apache-2.0 -> ~480-540 MB Q4 ONNX)
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

QWEN_BASE = "Qwen/Qwen3-0.6B"
QWEN_OUT = DRIVE_DIR / "med_arztbrief_qwen3_0_6b_de"

tok_q = AutoTokenizer.from_pretrained(QWEN_BASE)
if tok_q.pad_token is None:
    tok_q.pad_token = tok_q.eos_token

def format_qwen(row):
    txt = tok_q.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    return {"text": txt}

ds_train_q = Dataset.from_list(train_rows).map(format_qwen, remove_columns=list(train_rows[0].keys()))
ds_val_q = Dataset.from_list(val_rows).map(format_qwen, remove_columns=list(val_rows[0].keys()))

mdl_q = AutoModelForCausalLM.from_pretrained(QWEN_BASE, torch_dtype=torch.bfloat16)

cfg_q = SFTConfig(
    output_dir="/content/work_qwen3_0_6b",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=2.5e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.06,
    weight_decay=0.01,
    bf16=True,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    max_length=1024,
    dataset_text_field="text",
    report_to="none",
)

trainer_q = SFTTrainer(
    model=mdl_q,
    args=cfg_q,
    train_dataset=ds_train_q,
    eval_dataset=ds_val_q,
    processing_class=tok_q,
)
trainer_q.train()
trainer_q.save_model(str(QWEN_OUT))
tok_q.save_pretrained(str(QWEN_OUT))

del trainer_q, mdl_q, tok_q
gc.collect()
torch.cuda.empty_cache()

RESULTS.append(evaluate_model(str(QWEN_OUT), "NEU: Med-Arztbrief Qwen3-0.6B DE", disable_qwen_think=True))
"""

CELL_4_TRAIN_LFM2 = r"""
# 4. Full-Finetuning Modell 2: LiquidAI/LFM2-350M (~243-280 MB Q4 ONNX, Ultra-Leicht!)
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

LFM_BASE = "LiquidAI/LFM2-350M"
LFM_OUT = DRIVE_DIR / "med_arztbrief_lfm2_350m_de"

tok_l = AutoTokenizer.from_pretrained(LFM_BASE)
if tok_l.pad_token is None:
    tok_l.pad_token = tok_l.eos_token

def format_lfm(row):
    txt = tok_l.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=False
    )
    return {"text": txt}

ds_train_l = Dataset.from_list(train_rows).map(format_lfm, remove_columns=list(train_rows[0].keys()))
ds_val_l = Dataset.from_list(val_rows).map(format_lfm, remove_columns=list(val_rows[0].keys()))

mdl_l = AutoModelForCausalLM.from_pretrained(LFM_BASE, torch_dtype=torch.bfloat16)

cfg_l = SFTConfig(
    output_dir="/content/work_lfm2_350m",
    num_train_epochs=4,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=3.0e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.06,
    weight_decay=0.01,
    bf16=True,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    max_length=1024,
    dataset_text_field="text",
    report_to="none",
)

trainer_l = SFTTrainer(
    model=mdl_l,
    args=cfg_l,
    train_dataset=ds_train_l,
    eval_dataset=ds_val_l,
    processing_class=tok_l,
)
trainer_l.train()
trainer_l.save_model(str(LFM_OUT))
tok_l.save_pretrained(str(LFM_OUT))

del trainer_l, mdl_l, tok_l
gc.collect()
torch.cuda.empty_cache()

RESULTS.append(evaluate_model(str(LFM_OUT), "NEU: Med-Arztbrief LFM2-350M DE", disable_qwen_think=False))

print("\n=== KOPF-AN-KOPF-VERGLEICH (48 ungesehene Gold-40-Slots) ===")
print(f"{'Modell':36s} | {'Halluz.%':>8s} | {'Zahlen%':>8s} | {'Negat.%':>8s} | {'Stil-F1%':>8s} | {'Tok/s':>6s}")
print("-" * 88)
for r in RESULTS:
    print(f"{r['label']:36s} | {r['halluc_slot_pct']:7.1f}% | {r['num_recall_pct']:7.1f}% | {r['neg_pres_pct']:7.1f}% | {r['style_f1_pct']:7.1f}% | {r['tok_per_sec_gpu']:6.1f}")

(DRIVE_DIR / "phase3_slm_benchmark_results.json").write_text(
    json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8"
)
"""

CELL_5_EXPORT_ONNX = r"""
# 5. Sauberer Real-App-Check (6 realistische Klinik-Slots) + Browser-ONNX-Q4-Export
!pip install -q -U "onnx-ir" "onnxscript"
import gc, json, re, shutil, subprocess, time
from collections import Counter
from pathlib import Path
import torch, onnx
from onnxruntime.quantization import matmul_nbits_quantizer, quant_utils

DRIVE_DIR = Path('/content/drive/MyDrive/MedDictate_DE/phase3_arztbrief_slm')

# --- A) 30-Sekunden-Realitätscheck auf SAUBEREN, kurzen Klinik-Stichpunkten (wie im Browser!) ---
CLEAN_SLOTS = [
    ("Anamnese", "66 J. m, seit heute Morgen akut stechender Thoraxschmerz rechts, atemabhängig, Ruhedyspnoe (SpO2 89 % RL). Nikotin 40 py, Stopp vor 2 J. Art. Hypertonie, Hyperurikämie. Kein Trauma, kein Fieber, keine Allergien."),
    ("Befund", "66 J., AZ reduziert, EZ normosom (178 cm, 78 kg). Wach, voll orientiert (GCS 15). RR 164/96 mmHg, HF 108/min, AF 24/min, Temp 36,7 °C, SpO2 89 % RL -> 95 % unter 3 l O2. Pulmo: AG rechts aufgehoben, hypersonorer Klopfschall rechts. Cor rein, tachykard. Abdomen weich, kein Druckschmerz, keine Ödeme."),
    ("Verlauf", "Bei Spontanpneumothorax rechts sofortige Anlage einer 14-Ch-Thoraxdrainage in Monaldi-Position, zunächst Wasserschloss, ab Tag 2 Sog -15 cmH2O. Sistieren der Fistel an Tag 5, komplikationslose Entfernung an Tag 7 nach Röntgenkontrolle. Unter Ramipril 5 mg 1-0-0 stabiler Blutdruck."),
    ("Procedere", "Klinische Verlaufskontrolle und Röntgen-Thorax in 7 Tagen beim Hausarzt. Fadenzug an der Drainageneinstichstelle nach 10 Tagen. Strikte Nikotinkarenz, keine Flugreisen für 6 Wochen. Bei erneuter Dyspnoe sofortige Wiedervorstellung."),
    ("Anamnese", "74 J. w, Zuweisung bei progredienter Belastungsdyspnoe NYHA III und Beinödemen bds. seit 2 Wochen. Bekannte HFrEF (EF 35 %), VHF unter Apixaban 5 mg 1-0-1, DM Typ 2. Kein Thoraxschmerz, keine Synkopen, keine bekannten Allergien."),
    ("Verlauf", "Rekompensation mittels Furosemid 40 mg i.v. über 3 Tage mit Gewichtsabnahme um 4,2 kg. Labor: Kreatinin 1,35 mg/dl, Kalium 4,1 mmol/l, NT-proBNP rückläufig von 4800 auf 1650 pg/ml. Erweiterung der Herzinsuffizienztherapie um Empagliflozin 10 mg 1-0-0."),
]

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?", re.I)
_NEG_RE = re.compile(r"\b(kein(?:e|en|er|es|em)?|ohne|nicht|nie|verneint|ausschluss|ausgeschlossen|unauffällig|negativ)\b", re.I)

def _nums(t):
    out = set()
    for m in _NUM_RE.finditer(t or ""):
        c = re.sub(r"\s+", "", m.group(0)).replace(".", ",")
        if not re.fullmatch(r"\d", c):
            out.add(c)
    return out

def _negs(t):
    c = Counter()
    for m in _NEG_RE.finditer(t or ""):
        w = m.group(1).lower()
        c["kein" if w.startswith("kein") else w] += 1
    return c

def _clean_out(raw, slot):
    out = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.I)
    out = re.sub(r"<think>[\s\S]*$", "", out, flags=re.I).strip()
    out = re.sub(rf"^(?:\*{{1,2}}\s*)?{re.escape(slot)}\s*:?(?:\s*\*{{1,2}})?\s*:?\s*", "", out, flags=re.I)
    return re.sub(r"^\*+\s*", "", out).strip()

def run_clean_check(model_path, label, disable_think=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    mdl.eval()
    halluc, nhit, ntot, neghit, negtot = 0, 0, 0, 0, 0
    samples = []
    for slot, note in CLEAN_SLOTS:
        sys_p = (
            f'Du bist ein erfahrener deutscher Klinikarzt beim Schreiben eines Arztbriefs.\n'
            f'Aufgabe: Formuliere aus den Stichpunkten den Abschnitt "{slot}".\n'
            f'STRENGE REGELN:\n'
            f'- Verwende AUSSCHLIESSLICH die Fakten aus der Eingabe. Erfinde KEINE neuen Zahlen, Vitalwerte, Laborwerte, Diagnosen oder Medikamente.\n'
            f'- Behalte JEDE Zahl, JEDE Dosierung, JEDEN Wirkstoff und JEDE Verneinung (kein, keine, ohne, Ausschluss) exakt bei.\n'
            f'- Gib NUR den reinen Abschnittstext aus – keine Überschrift, keine Anrede, keine Grußformel, keine Floskeln.'
        )
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Abschnitt: {slot}\nEingabe:\n{note}\n\nAusgabe ({slot}):"}]
        kw = {"add_generation_prompt": True, "tokenize": False}
        if disable_think:
            kw["enable_thinking"] = False
        inp = tok(tok.apply_chat_template(msgs, **kw), return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            out_ids = mdl.generate(**inp, max_new_tokens=200, do_sample=False, repetition_penalty=1.08, pad_token_id=tok.eos_token_id)
        pred = _clean_out(tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), slot)
        sn, pn = _nums(note), _nums(pred)
        inv = sorted(pn - sn)
        if inv:
            halluc += 1
        ntot += len(sn)
        nhit += len(sn & pn)
        sneg, pneg = _negs(note), _negs(pred)
        for k, v in sneg.items():
            negtot += v
            neghit += min(v, pneg.get(k, 0))
        samples.append({"slot": slot, "input": note, "output": pred, "invented_nums": inv, "missed_nums": sorted(sn - pn)})
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "label": label,
        "halluc_slots": f"{halluc}/{len(CLEAN_SLOTS)}",
        "num_recall_pct": round(100.0 * nhit / max(1, ntot), 1),
        "neg_pres_pct": round(100.0 * neghit / max(1, negtot), 1),
        "samples": samples,
    }
    print(f"\n=== [{label}] Halluz.-Slots: {res['halluc_slots']} | Zahlen-Erhalt: {res['num_recall_pct']}% | Negation: {res['neg_pres_pct']}% ===")
    for s in samples[:3]:
        print(f"  [{s['slot']}] {s['output']}")
        if s["invented_nums"] or s["missed_nums"]:
            print(f"    -> erfunden={s['invented_nums']} | fehlend={s['missed_nums']}")
    return res

clean_results = []
for m_path, m_label, no_think in [
    ("Qwen/Qwen3-0.6B", "BASIS: Qwen3-0.6B", True),
    (str(DRIVE_DIR / "med_arztbrief_qwen3_0_6b_de"), "NEU: Med-Arztbrief Qwen3-0.6B DE", True),
    ("LiquidAI/LFM2-350M", "BASIS: LFM2-350M", False),
    (str(DRIVE_DIR / "med_arztbrief_lfm2_350m_de"), "NEU: Med-Arztbrief LFM2-350M DE", False),
]:
    try:
        clean_results.append(run_clean_check(m_path, m_label, no_think))
    except Exception as exc:
        print(f"[WARN] Check für {m_label} fehlgeschlagen: {exc}")

(DRIVE_DIR / "phase3_clean_sanity_check.json").write_text(
    json.dumps(clean_results, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("\n[OK] Gespeichert:", DRIVE_DIR / "phase3_clean_sanity_check.json")

# --- B) Browser-ONNX-Q4-Export (Transformers.js v4 kompatibel) ---
def export_browser_onnx(hf_model_dir: Path, out_onnx_dir: Path):
    print(f"\n=== Exportiere {hf_model_dir.name} -> {out_onnx_dir} ===")
    fp32_dir = Path("/content/tmp_onnx_fp32") / hf_model_dir.name
    if fp32_dir.exists():
        shutil.rmtree(fp32_dir)
    if out_onnx_dir.exists():
        shutil.rmtree(out_onnx_dir)
    (out_onnx_dir / "onnx").mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "optimum-cli", "export", "onnx",
            "--model", str(hf_model_dir),
            "--task", "text-generation-with-past",
            "--opset", "19",
            str(fp32_dir),
        ],
        check=True,
    )

    for f in fp32_dir.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".model"):
            shutil.copy2(f, out_onnx_dir / f.name)

    src_onnx = fp32_dir / "model.onnx"
    if not src_onnx.exists():
        src_onnx = next(fp32_dir.glob("*.onnx"))

    q4_out = out_onnx_dir / "onnx" / "model_q4.onnx"
    try:
        m = quant_utils.load_model_with_shape_infer(src_onnx)
    except Exception:
        m = onnx.load(str(src_onnx), load_external_data=True)

    quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model=m,
        bits=4,
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
    )
    quant.process()
    quant.model.save_model_to_file(str(q4_out), use_external_data_format=True)

    total_mb = sum(p.stat().st_size for p in out_onnx_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[OK] Fertiges Browser-ONNX-Bundle: {out_onnx_dir} ({total_mb:.1f} MB gesamt)")
    for p in sorted((out_onnx_dir / "onnx").iterdir()):
        print(f"  - onnx/{p.name}: {p.stat().st_size / (1024 * 1024):.1f} MB")

for src_name, dst_name in [
    ("med_arztbrief_qwen3_0_6b_de", "onnx_med_arztbrief_qwen3_0_6b_de"),
    ("med_arztbrief_lfm2_350m_de", "onnx_med_arztbrief_lfm2_350m_de"),
]:
    try:
        export_browser_onnx(DRIVE_DIR / src_name, DRIVE_DIR / dst_name)
    except Exception as exc:
        print(f"[WARN] Export für {src_name} fehlgeschlagen: {exc}")

print("\nFertig! Du kannst Colab jetzt trennen. Alles liegt dauerhaft auf Google Drive:", DRIVE_DIR)
"""


def build_notebook() -> None:
    cells = [
        md_cell(
            "# MedDictate DE — Phase 3: Super-Small Arztbrief-SLM (`Qwen3-0.6B` vs `LFM2-350M`)\n\n"
            "Trainiert und vergleicht zwei spezialisierte deutsche Arztbrief-Slot-Modelle auf deinen **420+40 Argon-Arztbriefen** "
            "(1.755 Fakten-Wächter-gefilterte Trainings-Slots, 0 % Leakage gegen die 40 Gold-Holdout-Fälle):\n"
            "- **Modell 1 (`Qwen/Qwen3-0.6B`, Apache-2.0):** ~480–540 MB Q4 ONNX (stärkstes Deutsch & Medizinwissen)\n"
            "- **Modell 2 (`LiquidAI/LFM2-350M`):** ~243–280 MB Q4 ONNX (ultraschnell auf 4-GB-Klinik-CPUs)\n\n"
            "**Laufzeit auf Colab Pro A100:** ca. 12–15 Minuten gesamt (beide Modelle + Vorher/Nachher-Evaluation + Browser-ONNX-Q4-Export)."
        ),
        code_cell(CELL_1_SETUP),
        code_cell(CELL_2_EVAL_UTILS),
        code_cell(CELL_3_TRAIN_QWEN),
        code_cell(CELL_4_TRAIN_LFM2),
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

    # Validate Python AST of every code cell
    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        code = "".join(l for l in cell["source"] if not l.lstrip().startswith(("!", "%")))
        ast.parse(code, filename=f"{OUT_NB.name}#cell{idx}")

    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Built & AST-validated: {OUT_NB} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
