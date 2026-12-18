"""Exports a German Whisper checkpoint (e.g. `primeline/whisper-tiny-german-1224` or
a Phase-3 fine-tuned model) into the exact `@huggingface/transformers` v4 ONNX layout:

    output_dir/
    ├── config.json
    ├── generation_config.json
    ├── preprocessor_config.json
    ├── tokenizer.json / tokenizer_config.json / vocab.json / merges.txt
    └── onnx/
        ├── encoder_model_quantized.onnx   (INT8 / q8)
        └── decoder_model_merged_quantized.onnx (INT8 / q8)

Also runs an automated ONNX Runtime CPU smoke test to verify output sanity.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def export_and_quantize_whisper(
    model_id: str,
    output_dir: Path,
    quantize_q8: bool = True,
) -> Path:
    output_dir = output_dir.resolve()
    raw_dir = output_dir / "_raw_fp32"
    onnx_dir = output_dir / "onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export_whisper] Exporting {model_id} to ONNX via optimum-cli...")
    cmd = [
        sys.executable,
        "-m",
        "optimum.exporters.onnx",
        "--model",
        model_id,
        "--task",
        "automatic-speech-recognition-with-past",
        str(raw_dir),
    ]
    subprocess.run(cmd, check=True)

    # Copy tokenizer & config files to root
    for item in raw_dir.iterdir():
        if item.is_file() and item.suffix in {".json", ".txt"}:
            shutil.copy2(item, output_dir / item.name)

    # Locate encoder and merged decoder ONNX files
    encoder_src = raw_dir / "encoder_model.onnx"
    decoder_src = raw_dir / "decoder_with_past_model.onnx"
    merged_src = raw_dir / "decoder_model_merged.onnx"
    target_decoder_src = merged_src if merged_src.exists() else decoder_src

    if not encoder_src.exists():
        raise FileNotFoundError(f"Expected {encoder_src} after optimum export.")
    if not target_decoder_src.exists():
        raise FileNotFoundError(f"Expected merged/past decoder ONNX in {raw_dir}.")

    if quantize_q8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        enc_q8 = onnx_dir / "encoder_model_quantized.onnx"
        dec_q8 = onnx_dir / "decoder_model_merged_quantized.onnx"
        print("[export_whisper] Applying dynamic INT8 (q8) quantization for Clinic CPU...")
        quantize_dynamic(str(encoder_src), str(enc_q8), weight_type=QuantType.QUInt8)
        quantize_dynamic(
            str(target_decoder_src),
            str(dec_q8),
            weight_type=QuantType.QUInt8,
            extra_options={"EnableSubgraph": True},
        )
        print(f"[export_whisper] Encoder INT8: {enc_q8.stat().st_size / 1e6:.1f} MB")
        print(f"[export_whisper] Decoder INT8: {dec_q8.stat().st_size / 1e6:.1f} MB")
    else:
        shutil.copy2(encoder_src, onnx_dir / "encoder_model.onnx")
        shutil.copy2(target_decoder_src, onnx_dir / "decoder_model_merged.onnx")

    # Smoke-test ONNX Runtime CPU loading
    import onnxruntime as ort

    for onnx_file in onnx_dir.glob("*.onnx"):
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        print(
            f"[smoke-test OK] {onnx_file.name} | inputs={[i.name for i in sess.get_inputs()]} "
            f"| outputs={[o.name for o in sess.get_outputs()]}"
        )

    shutil.rmtree(raw_dir, ignore_errors=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Whisper model to Transformers.js ONNX INT8")
    parser.add_argument("--model_id", default="primeline/whisper-tiny-german-1224")
    parser.add_argument("--output_dir", type=Path, default=Path("./out/primeline-whisper-tiny-de"))
    parser.add_argument("--no_quantize", action="store_true")
    args = parser.parse_args()
    export_and_quantize_whisper(args.model_id, args.output_dir, quantize_q8=not args.no_quantize)


if __name__ == "__main__":
    main()
