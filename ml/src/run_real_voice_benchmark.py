"""Runs the official Phase-2 Gate Benchmark against the user's real voice recordings
in `eval/recordings/` across all 3 local INT8 ONNX models in `web/public/models/`,
including clinical dictation post-processing (mirroring the browser app)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from evaluate_real_audio import run_folder_evaluation
from run_local_phase2_benchmark import (
    FastConformerRunner,
    ParakeetRunner,
    WhisperTinyDeRunner,
    ensure_16k,
)


def apply_basic_clinical_postprocess(text: str) -> str:
    """Lightweight Python mirror of web/src/postprocess for fair real-dictation scoring."""
    if not text.strip():
        return ""
    out = text
    # Spoken dictation commands
    out = re.sub(r"(?<![A-Za-zÄÖÜäöüß0-9])Doppelpunkt(?![A-Za-zÄÖÜäöüß0-9])", ":", out, flags=re.IGNORECASE)
    out = re.sub(r"(?<!\d\s)(?<![A-Za-zÄÖÜäöüß0-9])Komma(?![A-Za-zÄÖÜäöüß0-9])(?!\s\d)", ",", out, flags=re.IGNORECASE)
    out = re.sub(r"(?<![A-Za-zÄÖÜäöüß0-9])Punkt(?![A-Za-zÄÖÜäöüß0-9])", ".", out, flags=re.IGNORECASE)
    # Spoken decimals & units
    out = re.sub(r"(\d+)\s+Komma\s+(\d+)", r"\1,\2", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d+(?:,\d+)?)\s*Milligramm\b", r"\1 mg", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d+(?:,\d+)?)\s*Mikrogramm\b", r"\1 µg", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d+(?:,\d+)?)\s*Prozent\b", r"\1 %", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:Blutdruck|RR)\s+(\d{2,3})\s*(?:zu|/)\s*(\d{2,3})(?:\s*mm\s*Hg)?\b", r"RR \1/\2 mmHg", out, flags=re.IGNORECASE)
    # Spoken 3-part dosing schedules ("eins null eins" or "101" after mg)
    word_map = {"null": "0", "eins": "1", "ein": "1", "zwei": "2", "drei": "3", "0": "0", "1": "1", "2": "2", "3": "3"}
    pat = r"\b(" + "|".join(word_map) + r")\s+(" + "|".join(word_map) + r")\s+(" + "|".join(word_map) + r")\b"
    out = re.sub(pat, lambda m: "-".join(word_map[m.group(i).lower()] for i in (1, 2, 3)), out, flags=re.IGNORECASE)
    out = re.sub(r"\b(mg|µg)\s+([012])([012])([012])\b", r"\1 \2-\3-\4", out)
    # Clean spacing
    out = re.sub(r"\s+([.,:;!?])", r"\1", out)
    out = re.sub(r"([.,:;!?])\1+", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def main() -> None:
    prompts_json = ROOT / "eval" / "real_eval_prompts_de.json"
    rec_dir = ROOT / "eval" / "recordings"
    models_root = ROOT / "web" / "public" / "models"

    runners = [
        FastConformerRunner(models_root / "nemo-fastconformer-de-115m"),
        ParakeetRunner(models_root / "mediform-parakeet-medical-de"),
        WhisperTinyDeRunner(models_root / "primeline-whisper-tiny-de"),
    ]

    sizes = {
        "FastConformer 115M INT8": "136 MB",
        "Mediform Parakeet Medical DE INT8": "670 MB",
        "primeLine Whisper-Tiny DE INT8": "61 MB",
    }

    summaries: list[dict] = []
    for r in runners:
        def _tx(wav_path: Path, runner=r) -> tuple[str, float, float]:
            audio, sr = sf.read(str(wav_path), dtype="float32")
            a16 = ensure_16k(audio, sr)
            dur_ms = (len(a16) / 16000.0) * 1000.0
            raw_hyp, inf_ms = runner.transcribe(a16)
            hyp = apply_basic_clinical_postprocess(raw_hyp)
            return hyp, dur_ms, inf_ms

        s = run_folder_evaluation(prompts_json, rec_dir, _tx, r.name)
        summaries.append(s)
        print(
            f"{r.name:34s} | WER={s['overall_wer_pct']:5.1f}% | CER={s['overall_cer_pct']:4.1f}% | "
            f"MedRecall={s['med_term_recall_pct']:5.1f}% | Dosis={s['dosage_accuracy_pct']:5.1f}% | "
            f"Kurz={s['avg_short_latency_ms']}ms | LangRTF={s['avg_long_rtf']} | "
            f"Stille={s['silence_hallucination_rate_pct']}% | Gate={s['gate_verdict']}"
        )

    n_clips = summaries[0]["clips_evaluated"] if summaries else 0
    lines = [
        f"# MedDictate DE – Phase-2 Gate-Report (Echte Stimme inkl. Post-Processor · {n_clips} Clips)",
        "",
        "## Entscheidungs-Matrix (100 % echte Stimme, inkl. Diktierbefehle & Dosierungs-Formatierung)",
        "",
        "| Engine (INT8 ONNX, lokal) | Größe | WER | CER | Med-Recall | Dosierung | Kurz-Latenz (Ø) | Lang-RTF (Ø) | Stille-Halluz. | Gate-Urteil |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| **{s['model_name']}** | {sizes.get(s['model_name'], '')} | **{s['overall_wer_pct']} %** | "
            f"{s['overall_cer_pct']} % | **{s['med_term_recall_pct']} %** | **{s['dosage_accuracy_pct']} %** | "
            f"{s['avg_short_latency_ms']} ms | {s['avg_long_rtf']} | "
            f"{s['silence_hallucination_rate_pct']} % | `{s['gate_verdict']}` |"
        )

    lines.extend(["", "## Häufigste verfehlte Fachbegriffe je Engine", ""])
    for s in summaries:
        missed = ", ".join(f"{t} ({c}×)" for t, c in s["top_missed_med_terms"]) or "Keine!"
        lines.append(f"- **{s['model_name']}:** {missed}")

    lines.extend(["", f"## Alle {n_clips} Clips im Wort-für-Wort-Vergleich (nach Post-Processing)", ""])
    for i in range(n_clips):
        base_c = summaries[0]["clips"][i]
        lines.append(
            f"### `{base_c['prompt_id']}` ({base_c['category']}, {base_c['audio_duration_ms']/1000:.1f} s)"
        )
        lines.append(f"- **Referenz:** {base_c['reference'] or '(Stille)'}")
        for s in summaries:
            c = s["clips"][i]
            lines.append(
                f"- **{s['model_name']}** (WER {c['wer']*100:.1f} %, {c['inference_ms']:.0f} ms): `{c['hypothesis']}`"
            )
        lines.append("")

    out_md = ROOT / "eval" / "phase2_real_voice_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport gespeichert: {out_md}")


if __name__ == "__main__":
    main()
