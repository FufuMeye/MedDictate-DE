"""Publish MedDictate DE ONNX models (and optional 651-drug dataset) to Hugging Face Hub.

Usage:
  1. Authenticate once:
       hf auth login
     (or set HF_TOKEN in the environment with a Write token from https://huggingface.co/settings/tokens)
  2. Run dry-run to inspect model cards and files:
       python ml/src/publish_to_huggingface.py --dry-run
  3. Publish both ONNX models and update web/src/config/huggingface.ts + engines.ts:
       python ml/src/publish_to_huggingface.py
  4. Optionally also publish the 651-drug FLAC Parquet dataset:
       python ml/src/publish_to_huggingface.py --dataset-parquet path/to/train-00000-of-00001.parquet
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB_MODELS_DIR = ROOT / "web" / "public" / "models"
WEB_HF_CONFIG = ROOT / "web" / "src" / "config" / "huggingface.ts"
WEB_ENGINES_CONFIG = ROOT / "web" / "src" / "config" / "engines.ts"

PARAKEET_DIR = WEB_MODELS_DIR / "mediform-parakeet-medical-de"
FASTCONFORMER_DIR = WEB_MODELS_DIR / "nemo-fastconformer-de-115m"

PARAKEET_SLUG = "med-parakeet-627m-de-onnx"
FASTCONFORMER_SLUG = "med-fastconformer-115m-de-onnx"
DATASET_SLUG = "arzneistoffe-de-651-audio"


def build_parakeet_readme(repo_id: str) -> str:
    return f"""---
language:
- de
license: cc-by-nc-4.0
base_model: primeline/parakeet-primeline
pipeline_tag: automatic-speech-recognition
library_name: onnx
tags:
- medical
- clinical
- german
- asr
- parakeet
- fastconformer
- tdt
- onnx
- int8
- browser
- webassembly
---

# Med-Parakeet 627M DE (ONNX INT8)

German medical automatic speech recognition (ASR) model fine-tuned from [`primeline/parakeet-primeline`](https://huggingface.co/primeline/parakeet-primeline) and exported to `MatMul`-only INT8 ONNX for 100% local CPU and in-browser (`onnxruntime-web` WASM SIMD) inference.

## License & Commercial Use

This model is released under **CC-BY-NC-4.0 (Attribution-NonCommercial 4.0 International)**.

- **Permitted:** Non-commercial research, academic evaluation, and personal/non-commercial testing with attribution to the author (`YayaMe13`) and upstream base model [`primeline/parakeet-primeline`](https://huggingface.co/primeline/parakeet-primeline).
- **Prohibited without permission:** Any commercial use, commercial clinic/SaaS integration, or resale requires prior written permission and a separate commercial license from the author.

## Highlights

- **Architecture:** FastConformer-TDT (627M parameters, 8,192 SentencePiece tokens with native digits `0-9`)
- **Size:** 707 MB total (`encoder-model.int8.onnx` 653 MB + `decoder_joint-model.int8.onnx` 53.6 MB + `nemo128.onnx` + `vocab.txt`)
- **Privacy:** Runs 100% client-side in standard web browsers (no cloud transfer, GDPR / § 203 StGB friendly)
- **Speed:** ~20x real-time on standard desktop CPUs (RTF `0.045` in ONNX Runtime)

## Training Data (~50 h balanced mix)

- Real German clinical speech (`MultiMed-DE` train split) and clinical dictation (`GermSyntMedASR`)
- Full coverage of all **651 German IMPP M2 active pharmaceutical ingredients** spoken across 30 real German speaker profiles (`Qwen3-TTS`, 2,169 clips / 5.33 h)
- General German anchor (`FLEURS-DE`) to prevent domain forgetting

## Evaluation (`MedASR-Bench-DE`, 139 real human recordings, Full Browser Pipeline: 80 Hz HPF + Peak-Norm + ITN/OOV/LASA)

| Benchmark | WER | CER | Med-Recall | Dosage Acc. | Negation Pres. | LASA Swaps | Silence Halluc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MultiMed-DE` (60 unseen clinical clips) | **7.5 %** | **4.4 %** | **94.4 %** | — | **100.0 %** | **0** | — |
| `FLEURS-DE` (37 general speakers) | **6.4 %** | **2.0 %** | — | — | — | — | — |
| Physician Gold-Set (42 clinical dictations) | **19.4 %** | **8.0 %** | **66.4 %** | **90.9 %** | **96.6 %** | **0** | **0.0 %** |

*(Raw model without Post-Processing: MultiMed WER 7.1 %, FLEURS WER 6.5 %, Gold-Set WER 27.1 % / Med-Recall 48.4 %.)*

## Files

- `encoder-model.int8.onnx` — Quantized FastConformer encoder (`MatMul`-only INT8)
- `decoder_joint-model.int8.onnx` — Quantized TDT decoder + joint network
- `nemo128.onnx` — 128-bin Mel spectrogram preprocessor (16 kHz mono input)
- `vocab.txt` — 8,192 SentencePiece tokens + `<blk>`

## Download

```bash
hf download {repo_id}
```

## Clinical Safety Notice

This model is a dictation assistance tool and **not** a certified medical device (MDR). All clinical transcripts, dosages, and medication names require physician review before documentation.
"""


def build_fastconformer_readme(repo_id: str) -> str:
    return f"""---
language:
- de
license: cc-by-nc-4.0
base_model: nvidia/stt_de_fastconformer_hybrid_large_pc
pipeline_tag: automatic-speech-recognition
library_name: onnx
tags:
- medical
- clinical
- german
- asr
- fastconformer
- rnnt
- onnx
- int8
- browser
- webassembly
- lightweight
---

# Med-FastConformer 115M DE (ONNX INT8)

Lightweight German medical speech-to-text model (149 MB) fine-tuned from [`nvidia/stt_de_fastconformer_hybrid_large_pc`](https://huggingface.co/nvidia/stt_de_fastconformer_hybrid_large_pc) and exported to `MatMul`-only INT8 ONNX for older clinic PCs (4 GB RAM) and browser WASM inference.

## License & Commercial Use

This model is released under **CC-BY-NC-4.0 (Attribution-NonCommercial 4.0 International)**.

- **Permitted:** Non-commercial research, academic evaluation, and personal/non-commercial testing with attribution to the author (`YayaMe13`) and upstream base model [`nvidia/stt_de_fastconformer_hybrid_large_pc`](https://huggingface.co/nvidia/stt_de_fastconformer_hybrid_large_pc).
- **Prohibited without permission:** Any commercial use, commercial clinic/SaaS integration, or resale requires prior written permission and a separate commercial license from the author.

## Highlights

- **Architecture:** FastConformer-RNNT (115M parameters, 1,024 SentencePiece tokens, variable-length encoder without 30s padding)
- **Size:** 149 MB total (`encoder.int8.onnx` 131.7 MB + `decoder_joint.int8.onnx` 17.2 MB + `tokens.txt`)
- **Zero `<unk>` Number Normalization:** Trained with digitless spoken German number-words paired with client-side German clinical ITN
- **Speed:** ~30–60x real-time on standard desktop CPUs (RTF `0.017–0.036`)

## Evaluation (`MedASR-Bench-DE`, 139 real human recordings, Full Browser Pipeline: 80 Hz HPF + Peak-Norm + ITN/OOV/LASA)

| Benchmark | WER | CER | Med-Recall | Dosage Acc. | Negation Pres. | LASA Swaps | Silence Halluc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MultiMed-DE` (60 unseen clinical clips) | **14.5 %** | **9.1 %** | **82.2 %** | — | **89.3 %** | **0** | — |
| `FLEURS-DE` (37 general speakers) | **10.4 %** | **7.5 %** | — | — | — | — | — |
| Physician Gold-Set (42 clinical dictations) | 65.4 % | 46.7 % | 36.9 % | 31.8 % | **100.0 %** | **0** | **0.0 %** |

*(For high-density Latin/LASA medical dictation on systems with >=8 GB RAM, use `med-parakeet-627m-de-onnx`.)*

## Files

- `encoder.int8.onnx` — Quantized FastConformer encoder (`MatMul`-only INT8)
- `decoder_joint.int8.onnx` — Quantized RNNT decoder + joint network
- `tokens.txt` — 1,024 SentencePiece tokens + `<blk>`

## Download

```bash
hf download {repo_id}
```

## Clinical Safety Notice

This model is a dictation assistance tool and **not** a certified medical device (MDR). All transcripts require physician review.
"""


def build_dataset_readme(repo_id: str) -> str:
    return f"""---
language:
- de
license: cc-by-nc-4.0
task_categories:
- automatic-speech-recognition
tags:
- medical
- pharmacology
- german
- drugs
- impp
- audio
---

# Arzneistoffe-DE-651 (German Clinical Medication Audio Corpus)

Open German speech dataset covering all **651 active pharmaceutical ingredients (INN)** from the German IMPP M2 medication catalog in realistic clinical dosage and prescription sentences.

## License & Commercial Use

This dataset is released under **CC-BY-NC-4.0 (Attribution-NonCommercial 4.0 International)**.

- **Permitted:** Non-commercial research, academic training, and evaluation with attribution to the author (`YayaMe13`).
- **Prohibited without permission:** Commercial training, commercial product integration, or resale requires prior written permission and a separate commercial license from the author.

## Summary

- **Clips:** 2,169 audio clips (`5.33 hours`)
- **Format:** Lossless 16 kHz mono FLAC inside Hugging Face Parquet (`data/train-00000-of-00001.parquet`, ~337 MB)
- **Speaker Diversity:** 30 distinct real German speaker voice profiles synthesized via `Qwen3-TTS` (Apache-2.0)
- **Intended Use:** Fine-tuning and evaluating German medical ASR systems on pharmacological terminology and dosages

## Usage

```python
from datasets import load_dataset
ds = load_dataset("{repo_id}", split="train")
```
"""


def update_web_configs(namespace: str) -> None:
    hf_text = WEB_HF_CONFIG.read_text(encoding="utf-8")
    hf_updated = re.sub(
        r"export const HF_NAMESPACE = '[^']*';",
        f"export const HF_NAMESPACE = '{namespace}';",
        hf_text,
        count=1,
    )
    WEB_HF_CONFIG.write_text(hf_updated, encoding="utf-8")

    eng_text = WEB_ENGINES_CONFIG.read_text(encoding="utf-8")
    eng_text = re.sub(
        r"https://huggingface\.co/CoderViking/parakeet-tdt-0\.6b-v3-onnx/resolve/main",
        f"https://huggingface.co/{namespace}/{PARAKEET_SLUG}/resolve/main",
        eng_text,
    )
    eng_text = re.sub(
        r"https://huggingface\.co/csukuangfj/sherpa-onnx-nemo-transducer-stt_de_fastconformer_hybrid_large_pc-int8/resolve/main",
        f"https://huggingface.co/{namespace}/{FASTCONFORMER_SLUG}/resolve/main",
        eng_text,
    )
    WEB_ENGINES_CONFIG.write_text(eng_text, encoding="utf-8")
    print(f"[OK] Updated {WEB_HF_CONFIG.name} and {WEB_ENGINES_CONFIG.name} for namespace '{namespace}'")


def validate_local_files(directory: Path, required: list[str]) -> None:
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {directory}: {missing}")


def publish_model(
    api,
    repo_id: str,
    local_dir: Path,
    files: list[str],
    readme_text: str,
    private: bool,
    dry_run: bool,
) -> None:
    validate_local_files(local_dir, files)
    total_mb = sum((local_dir / name).stat().st_size for name in files) / (1024 * 1024)
    print(f"[MODEL] {repo_id} ({total_mb:.1f} MB, {len(files)} files)")
    if dry_run:
        for name in files:
            size_mb = (local_dir / name).stat().st_size / (1024 * 1024)
            print(f"  - {name} ({size_mb:.2f} MB)")
        print(f"  - README.md ({len(readme_text)} chars)")
        return

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    for name in files:
        print(f"  Uploading {name} ...")
        api.upload_file(
            path_or_fileobj=str(local_dir / name),
            path_in_repo=name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {name}",
        )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as tmp:
        tmp.write(readme_text)
        tmp_path = Path(tmp.name)
    try:
        api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add model card",
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"[OK] Live: https://huggingface.co/{repo_id}")


def publish_dataset(
    api,
    repo_id: str,
    parquet_path: Path,
    readme_text: str,
    private: bool,
    dry_run: bool,
) -> None:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Dataset parquet not found: {parquet_path}")
    size_mb = parquet_path.stat().st_size / (1024 * 1024)
    print(f"[DATASET] {repo_id} ({size_mb:.1f} MB)")
    if dry_run:
        print(f"  - data/train-00000-of-00001.parquet ({size_mb:.2f} MB)")
        print(f"  - README.md ({len(readme_text)} chars)")
        return

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(parquet_path),
        path_in_repo="data/train-00000-of-00001.parquet",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Arzneistoffe-DE-651 Parquet dataset",
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as tmp:
        tmp.write(readme_text)
        tmp_path = Path(tmp.name)
    try:
        api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Add dataset card",
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"[OK] Live: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish MedDictate DE models to Hugging Face Hub.")
    parser.add_argument("--namespace", default="", help="HF username or org (defaults to logged-in user)")
    parser.add_argument("--dataset-parquet", type=Path, default=None, help="Optional Parquet file for Arzneistoffe-DE-651")
    parser.add_argument("--private", action="store_true", help="Create private repositories")
    parser.add_argument("--no-web-update", action="store_true", help="Skip updating web/src/config/huggingface.ts")
    parser.add_argument("--dry-run", action="store_true", help="Validate files and print upload plan without uploading")
    args = parser.parse_args()

    api = None
    namespace = args.namespace.strip()

    if not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.whoami()
        if not namespace:
            namespace = info["name"]
        print(f"[AUTH] Logged in as '{info['name']}', publishing under '{namespace}'")
    elif not namespace:
        namespace = "dry-run-user"

    parakeet_repo = f"{namespace}/{PARAKEET_SLUG}"
    fastconformer_repo = f"{namespace}/{FASTCONFORMER_SLUG}"

    publish_model(
        api=api,
        repo_id=parakeet_repo,
        local_dir=PARAKEET_DIR,
        files=[
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
            "nemo128.onnx",
            "vocab.txt",
        ],
        readme_text=build_parakeet_readme(parakeet_repo),
        private=args.private,
        dry_run=args.dry_run,
    )

    publish_model(
        api=api,
        repo_id=fastconformer_repo,
        local_dir=FASTCONFORMER_DIR,
        files=[
            "encoder.int8.onnx",
            "decoder_joint.int8.onnx",
            "tokens.txt",
        ],
        readme_text=build_fastconformer_readme(fastconformer_repo),
        private=args.private,
        dry_run=args.dry_run,
    )

    if args.dataset_parquet:
        dataset_repo = f"{namespace}/{DATASET_SLUG}"
        publish_dataset(
            api=api,
            repo_id=dataset_repo,
            parquet_path=args.dataset_parquet,
            readme_text=build_dataset_readme(dataset_repo),
            private=args.private,
            dry_run=args.dry_run,
        )

    if not args.dry_run and not args.no_web_update:
        update_web_configs(namespace)


if __name__ == "__main__":
    main()
