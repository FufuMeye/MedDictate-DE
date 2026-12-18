"""Pre-Processing vs. Post-Processing Ablation Benchmark on all 139 Real Recordings.

Measures the exact isolated and combined impact of:
  1. Raw Audio (no DSP, no Post-Processing)
  2. + Audio Pre-Processing (80 Hz 1st-order high-pass filter + normalizeSpeechPeak, matching browser worklet/worker 1:1)
  3. + Clinical Post-Processing only (Real TS browser pipeline: ITN + Dictation + OOV-18k/BfArM-4.8k + LASA lock)
  4. Full Browser Pipeline (Audio Pre-Processing + Clinical Post-Processing)

Evaluates both hosted models (Med-Parakeet 627M DE & Med-FastConformer 115M DE) across:
  - Pillar 1: MultiMed-DE (60 unseen real German clinical clips)
  - Pillar 2: FLEURS-DE (37 real German speakers)
  - Pillar 3: Physician Gold-Set (42 real clinical recordings in eval/recordings/)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from run_local_phase2_benchmark import FastConformerRunner, ParakeetRunner
from run_medasr_bench_de import (
    eval_physician_set,
    eval_text_corpus,
    load_fleurs_de_test,
    load_multimed_de_test,
    load_physician_recordings,
)
from run_sota_upgrade_benchmark import run_real_ts_postprocess


def apply_browser_audio_preprocessing(samples: np.ndarray, sr: int = 16000) -> np.ndarray:
    """1:1 replica of web/public/audio-processor.worklet.js (80 Hz HPF) + hotwordTrie.ts (normalizeSpeechPeak)."""
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return x

    # 1. First-order 80 Hz high-pass filter: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    rc = 1.0 / (2.0 * math.pi * 80.0)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)

    try:
        from scipy.signal import lfilter

        y = lfilter([alpha, -alpha], [1.0, -alpha], x).astype(np.float32)
    except Exception:
        y = np.empty_like(x)
        prev_in = 0.0
        prev_out = 0.0
        for i in range(x.shape[0]):
            xi = float(x[i])
            yi = alpha * (prev_out + xi - prev_in)
            prev_in = xi
            prev_out = yi
            y[i] = yi

    # 2. Gentle peak normalization for quiet clinical microphones (never amplifies pure silence)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if 0.03 < peak < 0.55:
        gain = min(3.5, 0.7 / peak)
        y = np.clip(y * gain, -1.0, 1.0).astype(np.float32)

    return y


def transcribe_batch(runner, clips: list[dict], preprocess: bool) -> tuple[list[str], list[float]]:
    hyps: list[str] = []
    times_ms: list[float] = []
    for c in clips:
        audio = apply_browser_audio_preprocessing(c["audio"]) if preprocess else c["audio"]
        txt, inf_ms = runner.transcribe(audio)
        times_ms.append(float(inf_ms))
        hyps.append(str(txt))
    return hyps, times_ms


def run_ablation() -> None:
    print("Lade 3-Säulen-Testsets (MultiMed-DE, FLEURS-DE, Arzt-Gold-Set)...", flush=True)
    multimed = load_multimed_de_test(60)
    fleurs = load_fleurs_de_test(40)
    gold_label, gold = load_physician_recordings()
    print(f"Geladen: MultiMed={len(multimed)}, FLEURS={len(fleurs)}, {gold_label}", flush=True)

    models = [
        (
            "Med-Parakeet 627M DE (707 MB)",
            ParakeetRunner(ROOT / "web" / "public" / "models" / "mediform-parakeet-medical-de"),
        ),
        (
            "Med-FastConformer 115M DE (149 MB)",
            FastConformerRunner(ROOT / "web" / "public" / "models" / "nemo-fastconformer-de-115m"),
        ),
    ]

    results: list[dict] = []

    for model_name, runner in models:
        print(f"\n=== {model_name} ===", flush=True)

        # Pass A: Raw 16 kHz audio
        mm_raw, mm_t_raw = transcribe_batch(runner, multimed, preprocess=False)
        fl_raw, fl_t_raw = transcribe_batch(runner, fleurs, preprocess=False)
        gd_raw, gd_t_raw = transcribe_batch(runner, gold, preprocess=False)

        # Pass B: Browser Audio Pre-Processing (80 Hz HPF + Peak Normalization)
        mm_pre, mm_t_pre = transcribe_batch(runner, multimed, preprocess=True)
        fl_pre, fl_t_pre = transcribe_batch(runner, fleurs, preprocess=True)
        gd_pre, gd_t_pre = transcribe_batch(runner, gold, preprocess=True)

        # Post-Processing via real TypeScript browser pipeline
        mm_raw_post = run_real_ts_postprocess(mm_raw)
        fl_raw_post = run_real_ts_postprocess(fl_raw)
        gd_raw_post = run_real_ts_postprocess(gd_raw)

        mm_full = run_real_ts_postprocess(mm_pre)
        fl_full = run_real_ts_postprocess(fl_pre)
        gd_full = run_real_ts_postprocess(gd_pre)

        stages = [
            ("1. Roh (kein Pre, kein Post)", mm_raw, mm_t_raw, fl_raw, fl_t_raw, gd_raw, gd_t_raw),
            ("2. Nur Audio-Preprocessing (80 Hz HPF + Peak-Norm.)", mm_pre, mm_t_pre, fl_pre, fl_t_pre, gd_pre, gd_t_pre),
            ("3. Nur Post-Processing (ITN + OOV/BfArM + LASA)", mm_raw_post, mm_t_raw, fl_raw_post, fl_t_raw, gd_raw_post, gd_t_raw),
            ("4. Vollständig (Pre- + Post-Processing)", mm_full, mm_t_pre, fl_full, fl_t_pre, gd_full, gd_t_pre),
        ]

        model_rows = []
        for stage_name, mm_h, mm_t, fl_h, fl_t, gd_h, gd_t in stages:
            mm_m = eval_text_corpus(multimed, mm_h, mm_t, check_med_terms=True)
            fl_m = eval_text_corpus(fleurs, fl_h, fl_t, check_med_terms=False)
            gd_m = eval_physician_set(gold, gd_h, gd_t)
            row = {
                "model": model_name,
                "stage": stage_name,
                "multimed": mm_m,
                "fleurs": fl_m,
                "gold": gd_m,
            }
            model_rows.append(row)
            print(
                f"  {stage_name}\n"
                f"    MultiMed: WER={mm_m['wer_pct']}% | CER={mm_m['cer_pct']}% | MedRec={mm_m['med_term_recall_pct']}% | Neg={mm_m['negation_preservation_pct']}% | LASA={mm_m['lasa_swaps']}\n"
                f"    FLEURS:   WER={fl_m['wer_pct']}% | CER={fl_m['cer_pct']}%\n"
                f"    Gold-Set: WER={gd_m['wer_pct']}% | CER={gd_m['cer_pct']}% | MedRec={gd_m['med_term_recall_pct']}% | Dosis={gd_m['dosage_accuracy_pct']}% | Neg={gd_m['negation_preservation_pct']}% | LASA={gd_m['lasa_swaps']} | Stille={gd_m['silence_halluc_pct']}%",
                flush=True,
            )
        results.extend(model_rows)

    out_json = ROOT / "eval" / "pre_post_ablation_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Pre-Processing vs. Post-Processing Ablation (139 reale Aufnahmen)",
        "",
        f"Säulen: `MultiMed-DE` ({len(multimed)} Clips), `FLEURS-DE` ({len(fleurs)} Clips), `{gold_label}`.",
        "",
        "| Modell | Stufe | MultiMed WER | MultiMed Med-Rec | MultiMed Neg | FLEURS WER | Gold WER | Gold CER | Gold Dosis | Gold Neg | LASA | Stille |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        mm, fl, gd = r["multimed"], r["fleurs"], r["gold"]
        lines.append(
            f"| {r['model']} | {r['stage']} | {mm['wer_pct']:.1f} % | {mm['med_term_recall_pct']:.1f} % | "
            f"{mm['negation_preservation_pct']:.1f} % | {fl['wer_pct']:.1f} % | {gd['wer_pct']:.1f} % | "
            f"{gd['cer_pct']:.1f} % | {gd['dosage_accuracy_pct']:.1f} % | {gd['negation_preservation_pct']:.1f} % | "
            f"{mm['lasa_swaps'] + gd['lasa_swaps']} | {gd['silence_halluc_pct']:.1f} % |"
        )

    out_md = ROOT / "eval" / "pre_post_ablation_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[OK] Gespeichert: {out_md} & {out_json}", flush=True)


if __name__ == "__main__":
    run_ablation()
