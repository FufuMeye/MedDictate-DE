"""MedASR-Bench-DE: Reproducible 3-Pillar, 7-Metric German Medical ASR Benchmark Suite.

Evaluates any local ONNX browser model (Greedy & Beam-4 + 679-Drug BPE Trie + Real TypeScript
Browser ITN/Post-Processor) across three independent real-speech pillars:

  Pillar 1 — Public Real Human German Medical Speech:
      `leduckhai/MultiMed` (German/test split, 60 real human clinical clips, stratified for
      high medical term density + spontaneous clinical dialogue)
  Pillar 2 — Real Human General German (Anti-Forgetting Control):
      `google/fleurs` (de_de TEST split, 40 real human speakers)
  Pillar 3 — Physician Gold-Standard Clinical Safety Set:
      `eval/medasr_bench_de_prompts.json` (60-prompt 6-category Gold-Set) &
      `eval/real_eval_prompts_de.json` (existing physician recordings in `eval/recordings/`)

7 Clinical Safety & Performance Metrics:
  1. WER & CER (German-normalized)
  2. Medical Term / IMPP-651 Drug Recall (%)
  3. LASA Drug Swap Rate (%) — detects dangerous substitution of one real drug for another (Target: 0.0 %)
  4. Dosage & Numeric Accuracy (%) — mg, µg, 1-0-1, RR 135/85 mmHg, °C
  5. Clinical Negation Preservation (%) — kein/keine/ohne/Ausschluss/verneint (Target: 100.0 %)
  6. Silence Hallucination Rate (%) (Target: 0.0 %)
  7. Clinic PC CPU Real-Time Factor (RTF) & Latency
"""

from __future__ import annotations

import io
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from evaluate_real_audio import compute_cer, compute_wer, evaluate_prediction, normalize_for_wer
from run_local_phase2_benchmark import FastConformerRunner, ParakeetRunner, ensure_16k
from run_sota_upgrade_benchmark import (
    HotwordTriePy,
    get_default_medical_hotwords,
    run_real_ts_postprocess,
    transcribe_fastconformer_beam_trie,
    transcribe_parakeet_beam_trie,
)

# ---------------------------------------------------------------------------
# Clinical Safety Scorers: Negation Preservation & LASA Drug Swaps
# ---------------------------------------------------------------------------

GERMAN_NEGATION_RE = re.compile(
    r"\b(kein(?:e|en|er|es|em)?|ohne|nicht|nie|niemals|verneint|ausschluss|ausgeschlossen|unauffällig)\b",
    re.IGNORECASE,
)

MEDICAL_TERM_CUES_RE = re.compile(
    r"\b([a-zäöüß]+(?:itis|ose|omie|pathie|grafie|graphie|skopie|therapie|medikation|syndrom|insuffizienz|infarkt|embolie|thrombose|allergie|hypertonie|hypotonie|anämie|pneumonie|karzinom|tumor|ödem|erguss|fraktur|stenose|fibrose|nekrose|sepsis|ischämie|dyspnoe|aphasie|pares\w*|statin|pril|sartan|olol|prazol|mycin|cillin|xaban|zepam|morphon|codon|profen)|"
    r"arzt|klinik|krankenhaus|patient\w*|diagnos\w*|befund\w*|sympt\w*|schmerz\w*|blutdruck|herz\w*|lunge\w*|niere\w*|leber\w*|magen\w*|darm\w*|gehirn|nerv\w*|fieber|infekt\w*|medikament\w*|tablett\w*|dosier\w*|dosis|analgetik\w*|antibiotik\w*|insulin|kreatinin|kalium|troponin|hämoglobin|ekg|mrt|ct|röntgen|operation|op|narkose|impf\w*|alkoholabusus|hiv|diabetes|krebs|schlaganfall|epileps\w*)\b",
    re.IGNORECASE,
)


def load_impp_drug_set() -> set[str]:
    data = json.loads((ROOT / "ml" / "lexicon" / "arzneistoffe_de_v2.json").read_text(encoding="utf-8"))
    out: set[str] = set()
    for key in ("primary_substances", "additional_representatives"):
        for item in data.get(key, []):
            tok = item.strip().lower()
            if len(tok) >= 6 and " " not in tok and "/" not in tok:
                out.add(tok)
    return out


IMPP_DRUG_SET = load_impp_drug_set()


def score_negation_preservation(
    reference: str,
    hypothesis: str,
    explicit_negations: list[str] | None = None,
) -> tuple[int, int, list[str]]:
    """Returns (hits, total, missed_cues) for German clinical negation preservation."""
    norm_hyp = normalize_for_wer(hypothesis)
    if explicit_negations:
        hits = 0
        missed: list[str] = []
        for neg in explicit_negations:
            needle = normalize_for_wer(neg)
            cue = needle.split()[0] if needle.split() else ""
            if needle in norm_hyp or (len(cue) >= 4 and re.search(rf"\b{re.escape(cue)}", norm_hyp)):
                hits += 1
            else:
                missed.append(neg)
        return hits, len(explicit_negations), missed

    ref_cues = [m.group(1).lower() for m in GERMAN_NEGATION_RE.finditer(reference)]
    if not ref_cues:
        return 0, 0, []
    hyp_cues = [m.group(1).lower() for m in GERMAN_NEGATION_RE.finditer(hypothesis)]

    # Match negation cue counts (a stem match like kein/keine counts as preserved negation)
    def stem(w: str) -> str:
        if w.startswith("kein"):
            return "kein"
        if w.startswith("ausschl") or w.startswith("ausgeschl"):
            return "ausschl"
        return w

    ref_stems = [stem(c) for c in ref_cues]
    hyp_stems = [stem(c) for c in hyp_cues]
    remaining_hyp = list(hyp_stems)
    hits = 0
    missed = []
    for raw_c, st in zip(ref_cues, ref_stems):
        if st in remaining_hyp:
            remaining_hyp.remove(st)
            hits += 1
        else:
            missed.append(raw_c)
    return hits, len(ref_cues), missed


def score_lasa_swaps(
    reference: str,
    hypothesis: str,
    explicit_confusers: list[str] | None = None,
) -> tuple[int, list[str]]:
    """Detects dangerous LASA drug swaps where a real drug NOT in reference appears in hypothesis."""
    norm_ref = normalize_for_wer(reference)
    norm_hyp = normalize_for_wer(hypothesis)
    swaps: list[str] = []

    if explicit_confusers:
        for conf in explicit_confusers:
            c_norm = normalize_for_wer(conf)
            if c_norm and c_norm in norm_hyp and c_norm not in norm_ref:
                swaps.append(conf)
        return len(explicit_confusers), swaps

    # Global IMPP-651 drug swap audit on references that mention at least one IMPP drug
    ref_words = set(norm_ref.split())
    hyp_words = set(norm_hyp.split())
    ref_drugs = ref_words & IMPP_DRUG_SET
    if not ref_drugs:
        return 0, []
    spurious_drugs = (hyp_words & IMPP_DRUG_SET) - ref_drugs
    return len(ref_drugs), sorted(spurious_drugs)


def extract_medical_terms_from_text(text: str) -> list[str]:
    found = [m.group(0) for m in MEDICAL_TERM_CUES_RE.finditer(text)]
    # Preserve unique terms (case-insensitive)
    seen: set[str] = set()
    uniq: list[str] = []
    for term in found:
        low = term.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(term)
    return uniq


# ---------------------------------------------------------------------------
# Dataset Loaders (Cached via Hugging Face Hub)
# ---------------------------------------------------------------------------

def load_multimed_de_test(n_total: int = 60) -> list[dict]:
    """Loads 60 real human German clinical clips from `leduckhai/MultiMed` (German/test).

    Prioritizes high-density medical clips (up to 40) + diverse real clinical dialogue (20),
    all 2.0-22.0 s, deterministic selection.
    """
    pq_path = hf_hub_download(
        repo_id="leduckhai/MultiMed",
        filename="German/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tbl = pq.read_table(pq_path, columns=["audio", "text", "duration"])

    med_candidates: list[tuple[int, int, str]] = []
    other_candidates: list[tuple[int, str]] = []
    for i in range(tbl.num_rows):
        txt = (tbl["text"][i].as_py() or "").strip()
        dur = float(tbl["duration"][i].as_py() or 0.0)
        if not txt or not (2.0 <= dur <= 22.0):
            continue
        med_terms = extract_medical_terms_from_text(txt)
        if len(med_terms) >= 2:
            med_candidates.append((len(med_terms), i, txt))
        else:
            other_candidates.append((i, txt))

    med_candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: list[tuple[int, bool]] = []
    n_med = min(40, len(med_candidates))
    for _, idx, _ in med_candidates[:n_med]:
        chosen_indices.append((idx, True))

    rem = n_total - len(chosen_indices)
    if rem > 0 and other_candidates:
        step = max(1, len(other_candidates) // rem)
        for idx, _ in other_candidates[::step][:rem]:
            chosen_indices.append((idx, False))

    clips: list[dict] = []
    for idx, is_high_med in chosen_indices:
        a_dict = tbl["audio"][idx].as_py()
        txt = (tbl["text"][idx].as_py() or "").strip()
        if not a_dict or not a_dict.get("bytes"):
            continue
        arr, sr = sf.read(io.BytesIO(a_dict["bytes"]), dtype="float32")
        a16 = ensure_16k(arr, sr)
        clips.append(
            {
                "id": f"multimed-de-{idx:04d}",
                "audio": a16,
                "duration_ms": (len(a16) / 16000.0) * 1000.0,
                "text": txt,
                "high_med_density": is_high_med,
                "med_terms": extract_medical_terms_from_text(txt),
            }
        )
    return clips


def load_fleurs_de_test(n: int = 40) -> list[dict]:
    ds = load_dataset("google/fleurs", "de_de", split="test").cast_column("audio", Audio(decode=False))
    step = max(1, len(ds) // n)
    out: list[dict] = []
    for i in range(0, len(ds), step):
        if len(out) >= n:
            break
        row = ds[i]
        txt = (row.get("raw_transcription") or "").strip()
        if not txt:
            continue
        aud = row["audio"]
        raw_bytes = aud.get("bytes")
        arr, sr = sf.read(io.BytesIO(raw_bytes) if raw_bytes else aud["path"], dtype="float32")
        a16 = ensure_16k(arr, sr)
        if 1.5 <= len(a16) / 16000.0 <= 22.0:
            out.append(
                {
                    "id": f"fleurs-de-{i:04d}",
                    "audio": a16,
                    "duration_ms": (len(a16) / 16000.0) * 1000.0,
                    "text": txt,
                }
            )
    return out


def load_physician_recordings() -> tuple[str, list[dict]]:
    """Loads all recorded clips in `eval/recordings/` matching either the 60-clip
    MedASR-Bench-DE Gold-Set or the legacy 35-clip quick set."""
    gold_prompts = json.loads((ROOT / "eval" / "medasr_bench_de_prompts.json").read_text(encoding="utf-8"))["prompts"]
    quick_prompts = json.loads((ROOT / "eval" / "real_eval_prompts_de.json").read_text(encoding="utf-8"))["prompts"]
    rec_dir = ROOT / "eval" / "recordings"

    gold_clips = []
    for p in gold_prompts:
        wp = rec_dir / f"{p['id']}.wav"
        if wp.exists():
            arr, sr = sf.read(str(wp), dtype="float32")
            a16 = ensure_16k(arr, sr)
            gold_clips.append({"prompt": p, "audio": a16, "duration_ms": (len(a16) / 16000.0) * 1000.0})

    if gold_clips:
        return f"MedASR-Bench-DE Gold-Set ({len(gold_clips)}/60 Clips)", gold_clips

    quick_clips = []
    for p in quick_prompts:
        wp = rec_dir / f"{p['id']}.wav"
        if wp.exists():
            arr, sr = sf.read(str(wp), dtype="float32")
            a16 = ensure_16k(arr, sr)
            quick_clips.append({"prompt": p, "audio": a16, "duration_ms": (len(a16) / 16000.0) * 1000.0})
    return f"Arzt-Schnell-Set ({len(quick_clips)} Clips)", quick_clips


# ---------------------------------------------------------------------------
# Pillar Evaluators
# ---------------------------------------------------------------------------

def eval_text_corpus(
    clips: list[dict],
    hypotheses: list[str],
    infer_ms_list: list[float],
    check_med_terms: bool = False,
) -> dict:
    wer_vals = []
    cer_vals = []
    neg_hit = 0
    neg_tot = 0
    med_hit = 0
    med_tot = 0
    lasa_checked = 0
    lasa_swaps = 0
    tot_dur_ms = 0.0
    tot_inf_ms = 0.0

    for c, hyp, inf_ms in zip(clips, hypotheses, infer_ms_list):
        ref = c["text"]
        wer_vals.append(compute_wer(ref, hyp))
        cer_vals.append(compute_cer(ref, hyp))
        tot_dur_ms += c["duration_ms"]
        tot_inf_ms += inf_ms

        nh, nt, _ = score_negation_preservation(ref, hyp)
        neg_hit += nh
        neg_tot += nt

        lc, sw = score_lasa_swaps(ref, hyp)
        lasa_checked += lc
        lasa_swaps += len(sw)

        if check_med_terms and c.get("med_terms"):
            norm_h = normalize_for_wer(hyp)
            for term in c["med_terms"]:
                med_tot += 1
                if normalize_for_wer(term) in norm_h:
                    med_hit += 1

    return {
        "n": len(clips),
        "wer_pct": round(float(np.mean(wer_vals)) * 100.0, 1) if wer_vals else 0.0,
        "cer_pct": round(float(np.mean(cer_vals)) * 100.0, 1) if cer_vals else 0.0,
        "med_term_recall_pct": round((med_hit / med_tot) * 100.0, 1) if med_tot else None,
        "negation_preservation_pct": round((neg_hit / neg_tot) * 100.0, 1) if neg_tot else None,
        "negation_total": neg_tot,
        "lasa_swaps": lasa_swaps,
        "lasa_checked": lasa_checked,
        "rtf": round(tot_inf_ms / tot_dur_ms, 3) if tot_dur_ms > 0 else 0.0,
    }


def eval_physician_set(
    clips: list[dict],
    hypotheses: list[str],
    infer_ms_list: list[float],
) -> dict:
    speech_evals = []
    sil_total = 0
    sil_halluc = 0
    neg_hit = 0
    neg_tot = 0
    lasa_checked = 0
    lasa_swaps: list[tuple[str, str]] = []
    tot_dur_ms = 0.0
    tot_inf_ms = 0.0
    med_hit = 0
    med_tot = 0
    dose_hit = 0
    dose_tot = 0

    for c, hyp, inf_ms in zip(clips, hypotheses, infer_ms_list):
        p = c["prompt"]
        ev = evaluate_prediction(p, hyp, c["duration_ms"], inf_ms)
        tot_dur_ms += c["duration_ms"]
        tot_inf_ms += inf_ms
        if p["category"] == "silence":
            sil_total += 1
            if ev.hallucinated_on_silence:
                sil_halluc += 1
            continue
        speech_evals.append(ev)
        med_hit += ev.med_terms_hit
        med_tot += ev.med_terms_total
        dose_hit += ev.dosages_hit
        dose_tot += ev.dosages_total

        nh, nt, _ = score_negation_preservation(p["text"], hyp, p.get("negations") or None)
        neg_hit += nh
        neg_tot += nt

        lc, sw = score_lasa_swaps(p["text"], hyp, p.get("lasaConfusers") or None)
        lasa_checked += lc
        for s in sw:
            lasa_swaps.append((p["id"], s))

    return {
        "n": len(clips),
        "wer_pct": round(float(np.mean([e.wer for e in speech_evals])) * 100.0, 1) if speech_evals else 0.0,
        "cer_pct": round(float(np.mean([e.cer for e in speech_evals])) * 100.0, 1) if speech_evals else 0.0,
        "med_term_recall_pct": round((med_hit / med_tot) * 100.0, 1) if med_tot else 100.0,
        "dosage_accuracy_pct": round((dose_hit / dose_tot) * 100.0, 1) if dose_tot else 100.0,
        "negation_preservation_pct": round((neg_hit / neg_tot) * 100.0, 1) if neg_tot else None,
        "negation_total": neg_tot,
        "lasa_swaps": len(lasa_swaps),
        "lasa_swap_details": lasa_swaps,
        "lasa_checked": lasa_checked,
        "silence_halluc_pct": round((sil_halluc / sil_total) * 100.0, 1) if sil_total else 0.0,
        "rtf": round(tot_inf_ms / tot_dur_ms, 3) if tot_dur_ms > 0 else 0.0,
    }


def main() -> None:
    print("[MedASR-Bench-DE] Lade Säule 1: leduckhai/MultiMed (German/test, 60 echte Medizin-Clips)...")
    multimed_clips = load_multimed_de_test(60)
    high_med_count = sum(1 for c in multimed_clips if c["high_med_density"])
    print(f"  -> {len(multimed_clips)} MultiMed-DE Clips geladen ({high_med_count} High-Density Medizin)")

    print("[MedASR-Bench-DE] Lade Säule 2: google/fleurs (de_de test, 40 echte Sprecher)...")
    fleurs_clips = load_fleurs_de_test(40)
    print(f"  -> {len(fleurs_clips)} FLEURS-DE Clips geladen")

    phys_label, phys_clips = load_physician_recordings()
    print(f"[MedASR-Bench-DE] Lade Säule 3: {phys_label}")

    hotwords = get_default_medical_hotwords()
    models_root = ROOT / "web" / "public" / "models"

    model_specs = [
        (
            "NEU: Med-Parakeet 627M DE (Colab, 707 MB, Beam-4 + 679-Trie + ITN)",
            "parakeet",
            models_root / "mediform-parakeet-medical-de",
            True,
        ),
        (
            "NEU: Med-Parakeet 627M DE (Colab, 707 MB, Greedy + ITN)",
            "parakeet",
            models_root / "mediform-parakeet-medical-de",
            False,
        ),
        (
            "ALT: Mediform Parakeet Medical DE (933 MB, Greedy + ITN)",
            "parakeet",
            models_root / "_backup_mediform-parakeet-medical-de",
            False,
        ),
        (
            "NEU: Med-FastConformer 115M v2 (Colab, 149 MB, Beam-4 + 679-Trie + ITN)",
            "fastconformer",
            models_root / "nemo-fastconformer-de-115m",
            True,
        ),
        (
            "NEU: Med-FastConformer 115M v2 (Colab, 149 MB, Greedy + ITN)",
            "fastconformer",
            models_root / "nemo-fastconformer-de-115m",
            False,
        ),
        (
            "ALT: FastConformer 115M Baseline (136 MB, Beam-4 + 679-Trie + ITN)",
            "fastconformer",
            models_root / "_baseline_nemo-fastconformer-de-115m",
            True,
        ),
    ]

    # Cache loaded ONNX sessions by model directory so Parakeet isn't loaded twice
    loaded_runners: dict[Path, tuple[object, HotwordTriePy]] = {}
    all_results: list[dict] = []

    for label, kind, mdir, use_beam_trie in model_specs:
        if not mdir.exists():
            print(f"[SKIP] {label} (nicht vorhanden: {mdir})")
            continue
        print(f"\n=== Bewerte: {label} ===")
        if mdir not in loaded_runners:
            if kind == "parakeet":
                r = ParakeetRunner(mdir)
                trie = HotwordTriePy(r.vocab, hotwords)
            else:
                r = FastConformerRunner(mdir, custom_name=label)
                trie = HotwordTriePy(r.tokens, hotwords)
            loaded_runners[mdir] = (r, trie)
        runner, trie = loaded_runners[mdir]

        def run_batch(audio_list: list[np.ndarray]) -> tuple[list[str], list[float]]:
            raw_texts: list[str] = []
            ms_list: list[float] = []
            for a in audio_list:
                if use_beam_trie:
                    if kind == "parakeet":
                        txt, ms = transcribe_parakeet_beam_trie(runner, trie, a, beam_size=4)
                    else:
                        txt, ms = transcribe_fastconformer_beam_trie(runner, trie, a, beam_size=4)
                else:
                    txt, ms = runner.transcribe(a)
                raw_texts.append(txt)
                ms_list.append(ms)
            post_texts = run_real_ts_postprocess(raw_texts)
            return post_texts, ms_list

        # Pillar 1: MultiMed-DE (Real Human German Medical)
        mm_hyps, mm_ms = run_batch([c["audio"] for c in multimed_clips])
        mm_all = eval_text_corpus(multimed_clips, mm_hyps, mm_ms, check_med_terms=True)
        mm_hi_idx = [i for i, c in enumerate(multimed_clips) if c["high_med_density"]]
        mm_high = eval_text_corpus(
            [multimed_clips[i] for i in mm_hi_idx],
            [mm_hyps[i] for i in mm_hi_idx],
            [mm_ms[i] for i in mm_hi_idx],
            check_med_terms=True,
        )
        print(
            f"  [MultiMed-DE] WER={mm_all['wer_pct']}% | CER={mm_all['cer_pct']}% | "
            f"Med-Recall={mm_all['med_term_recall_pct']}% | Negation={mm_all['negation_preservation_pct']}% | "
            f"LASA-Swaps={mm_all['lasa_swaps']} | RTF={mm_all['rtf']}"
        )

        # Pillar 2: FLEURS-DE (General German Control)
        fl_hyps, fl_ms = run_batch([c["audio"] for c in fleurs_clips])
        fl_res = eval_text_corpus(fleurs_clips, fl_hyps, fl_ms, check_med_terms=False)
        print(f"  [FLEURS-DE]   WER={fl_res['wer_pct']}% | CER={fl_res['cer_pct']}% | RTF={fl_res['rtf']}")

        # Pillar 3: Physician Recordings
        ph_hyps, ph_ms = run_batch([c["audio"] for c in phys_clips])
        ph_res = eval_physician_set(phys_clips, ph_hyps, ph_ms)
        print(
            f"  [{phys_label}] WER={ph_res['wer_pct']}% | CER={ph_res['cer_pct']}% | "
            f"Med-Recall={ph_res['med_term_recall_pct']}% | Dosis={ph_res['dosage_accuracy_pct']}% | "
            f"Negation={ph_res['negation_preservation_pct']}% | LASA={ph_res['lasa_swaps']} | "
            f"Stille-Halluz={ph_res['silence_halluc_pct']}%"
        )

        all_results.append(
            {
                "model": label,
                "multimed_de_all": mm_all,
                "multimed_de_high_med": mm_high,
                "fleurs_de_test": fl_res,
                "physician_set_label": phys_label,
                "physician_set": ph_res,
            }
        )

    # Write JSON & Markdown Leaderboard Report
    json_out = ROOT / "eval" / "medasr_bench_de_results.json"
    json_out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# MedASR-Bench-DE – Offizieller 3-Säulen- & 7-Metriken-Medizin-Benchmark (Deutsch)\n",
        f"- **Säule 1 (Öffentliche echte deutsche Medizin-Sprache):** `leduckhai/MultiMed` (`German/test`, {len(multimed_clips)} echte Clips, davon {high_med_count} High-Density Medizin)",
        f"- **Säule 2 (Allgemeines Deutsch / Anti-Forgetting):** `google/fleurs` (`de_de` TEST, {len(fleurs_clips)} echte Sprecher)",
        f"- **Säule 3 (Eigene Arzt-Aufnahmen):** {phys_label}",
        "- **Post-Processor:** 100 % echte Browser-Pipeline (`germanItn.ts` + `clinicalFormatting.ts` + `fuzzyDrugMatcher.ts`)",
        "",
        "## Säule 1: `leduckhai/MultiMed` (Echte menschliche deutsche Medizin-Sprache, 60 Clips)\n",
        "| Modell | WER (%) | CER (%) | High-Med WER (%) | Med-Begriff-Recall (%) | Negations-Erhalt (%) | LASA-Swaps | CPU-RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        m = r["multimed_de_all"]
        mh = r["multimed_de_high_med"]
        med_rec = f"{m['med_term_recall_pct']:.1f} %" if m["med_term_recall_pct"] is not None else "–"
        neg_rec = f"{m['negation_preservation_pct']:.1f} %" if m["negation_preservation_pct"] is not None else "–"
        md.append(
            f"| **{r['model']}** | {m['wer_pct']:.1f} % | {m['cer_pct']:.1f} % | {mh['wer_pct']:.1f} % | {med_rec} | {neg_rec} | {m['lasa_swaps']} | {m['rtf']:.3f} |"
        )

    md.extend(
        [
            "",
            "## Säule 2 (`google/fleurs` de_de) & Säule 3 (Eigene Arzt-Aufnahmen – alle 7 Klinik-Metriken)\n",
            "| Modell | FLEURS WER | Arzt WER | Arzt CER | Med-Recall | Dosierung | Negations-Erhalt | LASA-Swaps | Stille-Halluz. | CPU-RTF |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in all_results:
        fl = r["fleurs_de_test"]
        ph = r["physician_set"]
        neg_p = f"{ph['negation_preservation_pct']:.1f} %" if ph["negation_preservation_pct"] is not None else "–"
        md.append(
            f"| **{r['model']}** | {fl['wer_pct']:.1f} % | {ph['wer_pct']:.1f} % | {ph['cer_pct']:.1f} % | {ph['med_term_recall_pct']:.1f} % | {ph['dosage_accuracy_pct']:.1f} % | {neg_p} | {ph['lasa_swaps']} | {ph['silence_halluc_pct']:.1f} % | {ph['rtf']:.3f} |"
        )

    md_out = ROOT / "eval" / "medasr_bench_de_report.md"
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[FERTIG] MedASR-Bench-DE Report gespeichert:\n  - {md_out}\n  - {json_out}")


if __name__ == "__main__":
    main()
