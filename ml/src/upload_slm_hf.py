"""Uploads the verified Browser ONNX Q4/Q4F16 Arztbrief SLM bundle to Hugging Face Hub
(`YayaMe13/med-arztbrief-lfm25-1.2b-de-onnx`, CC-BY-NC-4.0)."""

from __future__ import annotations

from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = ROOT / "ml" / "exports" / "med-arztbrief-lfm25-1.2b-de-onnx"
REPO_ID = "YayaMe13/med-arztbrief-lfm25-1.2b-de-onnx"


def main() -> None:
    required = [
        "README.md",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "onnx/model_q4f16.onnx",
        "onnx/model_q4f16.onnx_data",
        "onnx/model_q4.onnx",
        "onnx/model_q4.onnx_data",
    ]
    for rel in required:
        p = EXPORT_DIR / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty required file: {p}"

    api = HfApi()
    me = api.whoami()
    print(f"[HF] Authenticated as: {me.get('name')}")
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    print(f"[HF] Uploading {EXPORT_DIR} -> https://huggingface.co/{REPO_ID} ...")
    api.upload_folder(
        folder_path=str(EXPORT_DIR),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Upload Med-Arztbrief LFM2.5 1.2B DE v2 ONNX Q4 & Q4F16 (CC-BY-NC-4.0)",
    )
    print(f"[OK] Published: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
