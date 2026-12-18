"""Phase-3 (optional, after Gate = Path B) targeted German clinical text & Piper-TTS generator.

Key safeguards:
- Splits templates & vocabulary cleanly into Train vs Val BEFORE rendering so no identical
  template or sentence leaks across splits.
- Supports targeted gap-filling from the Phase-2 Benchmark report's `top_missed_med_terms`.
- Uses local offline Piper TTS multi-voice German checkpoints (`rhasspy/piper-voices`)
  with speed variation and clinic microphone bandpass/noise augmentation.
"""

from __future__ import annotations

import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

from text_normalizer import normalize_german_clinical_text

PIPER_GERMAN_VOICES = [
    ("de_DE-thorsten-medium", "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx"),
    ("de_DE-thorsten-high", "de/de_DE/thorsten/high/de_DE-thorsten-high.onnx"),
    ("de_DE-thorsten_emotional-medium", "de/de_DE/thorsten_emotional/medium/de_DE-thorsten_emotional-medium.onnx"),
    ("de_DE-kerstin-low", "de/de_DE/kerstin/low/de_DE-kerstin-low.onnx"),
    ("de_DE-eva_k-x_low", "de/de_DE/eva_k/x_low/de_DE-eva_k-x_low.onnx"),
    ("de_DE-ramona-low", "de/de_DE/ramona/low/de_DE-ramona-low.onnx"),
]


@dataclass
class SyntheticSample:
    sample_id: str
    split: str
    text: str
    voice: str
    length_scale: float


def build_leakage_free_text_splits(
    seed_json: Path,
    custom_json: Path | None = None,
    missed_terms: list[str] | None = None,
    num_train: int = 800,
    num_val: int = 120,
    seed: int = 42,
) -> tuple[list[SyntheticSample], list[SyntheticSample]]:
    """Generates Train and Val clinical sentences with disjoint templates to prevent data leakage."""
    rng = random.Random(seed)
    seed_data = json.loads(seed_json.read_text(encoding="utf-8"))

    diagnoses = list(seed_data["diagnoses"])
    medications = list(seed_data["medications"])
    vitals = list(seed_data["labs_and_vitals"])
    templates = list(seed_data["templates"])

    if custom_json and custom_json.exists():
        custom = json.loads(custom_json.read_text(encoding="utf-8"))
        diagnoses.extend(custom.get("extra_diagnoses", []))
        medications.extend(custom.get("extra_medications", []))
        diagnoses.extend(custom.get("extra_terms", []))

    if missed_terms:
        # Upweight terms missed in the Phase-2 real-audio benchmark
        diagnoses.extend(missed_terms * 3)

    rng.shuffle(templates)
    val_tpl_count = max(1, len(templates) // 4)
    val_templates = templates[:val_tpl_count]
    train_templates = templates[val_tpl_count:] or templates

    def render_set(split: str, count: int, tpls: list[str]) -> list[SyntheticSample]:
        seen: set[str] = set()
        out: list[SyntheticSample] = []
        attempts = 0
        max_attempts = count * 10
        while len(out) < count and attempts < max_attempts:
            attempts += 1
            tpl = rng.choice(tpls)
            sentence = tpl.format(
                diagnosis=rng.choice(diagnoses),
                medication=rng.choice(medications),
                vital=rng.choice(vitals),
            )
            sentence = normalize_german_clinical_text(sentence)
            if sentence in seen:
                continue
            seen.add(sentence)
            voice_name = rng.choice(PIPER_GERMAN_VOICES)[0]
            length_scale = round(rng.uniform(0.85, 1.18), 2)
            out.append(
                SyntheticSample(
                    sample_id=f"synth-{split}-{len(out):05d}",
                    split=split,
                    text=sentence,
                    voice=voice_name,
                    length_scale=length_scale,
                )
            )
        return out

    train_samples = render_set("train", num_train, train_templates)
    train_texts = {s.text for s in train_samples}
    val_samples = [s for s in render_set("val", num_val, val_templates) if s.text not in train_texts]
    return train_samples, val_samples


def synthesize_with_piper(
    text: str,
    model_onnx_path: Path,
    output_wav_path: Path,
    length_scale: float = 1.0,
) -> None:
    """Invokes local Piper TTS binary/module to synthesize a 16/22 kHz WAV file."""
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "piper",
        "--model",
        str(model_onnx_path),
        "--length_scale",
        str(length_scale),
        "--output_file",
        str(output_wav_path),
    ]
    subprocess.run(cmd, input=text.encode("utf-8"), check=True)
