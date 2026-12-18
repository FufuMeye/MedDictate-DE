"""Compares Baseline FastConformer 115M vs Fine-Tuned Med-FastConformer 115M vs Parakeet Medical DE
on the user's 14 real voice recordings in `eval/recordings/`."""

from __future__ import annotations

import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from evaluate_real_audio import run_folder_evaluation
from run_local_phase2_benchmark import FastConformerRunner, ParakeetRunner, ensure_16k
from run_real_voice_benchmark import apply_basic_clinical_postprocess


def main() -> None:
    prompts_json = ROOT / "eval" / "real_eval_prompts_de.json"
    rec_dir = ROOT / "eval" / "recordings"
    models_root = ROOT / "web" / "public" / "models"

    runners = [
        FastConformerRunner(models_root / "_baseline_nemo-fastconformer-de-115m", "FastConformer 115M (Baseline VORHER)"),
        FastConformerRunner(models_root / "nemo-fastconformer-de-115m", "Med-FastConformer 115M (GEFINETUNT)"),
        ParakeetRunner(models_root / "mediform-parakeet-medical-de"),
    ]

    summaries: list[dict] = []
    for r in runners:
        def _tx(wav_path: Path, runner=r) -> tuple[str, float, float]:
            audio, sr = sf.read(str(wav_path), dtype="float32")
            a16 = ensure_16k(audio, sr)
            dur_ms = (len(a16) / 16000.0) * 1000.0
            raw_hyp, inf_ms = runner.transcribe(a16)
            return apply_basic_clinical_postprocess(raw_hyp), dur_ms, inf_ms

        s = run_folder_evaluation(prompts_json, rec_dir, _tx, r.name)
        summaries.append(s)
        print(
            f"{r.name:38s} | WER={s['overall_wer_pct']:5.1f}% | CER={s['overall_cer_pct']:4.1f}% | "
            f"MedRecall={s['med_term_recall_pct']:5.1f}% | Dosis={s['dosage_accuracy_pct']:5.1f}% | "
            f"Kurz={s['avg_short_latency_ms']}ms | LangRTF={s['avg_long_rtf']} | "
            f"Stille={s['silence_hallucination_rate_pct']}%"
        )

    out = [
        "# Vorher vs. Nachher: Med-FastConformer 115M (14 echte Aufnahmen)",
        "",
        "| Modell | Größe | WER | CER | Med-Recall | Dosierung | Kurz (Ø) | Lang-RTF | Stille-Halluz. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    sizes = ["136 MB", "136 MB", "933 MB"]
    for s, sz in zip(summaries, sizes):
        out.append(
            f"| **{s['model_name']}** | {sz} | **{s['overall_wer_pct']} %** | {s['overall_cer_pct']} % | "
            f"**{s['med_term_recall_pct']} %** | **{s['dosage_accuracy_pct']} %** | "
            f"{s['avg_short_latency_ms']} ms | {s['avg_long_rtf']} | {s['silence_hallucination_rate_pct']} % |"
        )

    out.extend(["", "## Alle 14 Clips im Wort-für-Wort-Vergleich", ""])
    n = summaries[0]["clips_evaluated"]
    for i in range(n):
        b = summaries[0]["clips"][i]
        f = summaries[1]["clips"][i]
        p = summaries[2]["clips"][i]
        out.append(f"### `{b['prompt_id']}` ({b['category']}, {b['audio_duration_ms']/1000:.1f} s)")
        out.append(f"- **Referenz:** {b['reference'] or '(Stille)'}")
        out.append(f"- **Baseline 115M** (WER {b['wer']*100:.1f} %): `{b['hypothesis']}`")
        out.append(f"- **GEFINETUNT 115M** (WER {f['wer']*100:.1f} %, {f['inference_ms']:.0f} ms): `{f['hypothesis']}`")
        out.append(f"- **Parakeet 627M** (WER {p['wer']*100:.1f} %): `{p['hypothesis']}`")
        out.append("")

    rep = ROOT / "eval" / "phase3_before_after_report.md"
    rep.write_text("\n".join(out), encoding="utf-8")
    print(f"\nReport gespeichert: {rep}")


if __name__ == "__main__":
    main()
