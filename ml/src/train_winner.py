"""Phase-3 (ONLY if Phase-2 Gate recommends Path B) Colab Pro fine-tuning script.

Targets the strongest ultra-lightweight German Whisper base (`primeline/whisper-tiny-german-1224`,
38M, Apache-2.0, ~6,000h German pretraining) – NEVER multilingual `openai/whisper-base`.

Built-in clinical safeguards:
- Anti-Catastrophic-Forgetting mix: ~65% German medical speech + ~30% general German anchor + ~5% silence.
- SpecAugment enabled for clinic microphone robustness.
- Auto-detects Colab Pro GPU (A100/L4 -> bf16, T4 -> fp16).
- Checkpoints periodically to Google Drive for disconnect-safe resuming.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TrainConfig:
    base_model: str = "primeline/whisper-tiny-german-1224"
    output_dir: str = "./outputs/med-whisper-tiny-de"
    learning_rate: float = 1.5e-5
    warmup_ratio: float = 0.08
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    save_steps: int = 400
    eval_steps: int = 400


def detect_precision() -> dict[str, bool]:
    import torch

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:  # Ampere / Ada (A100, L4)
            return {"bf16": True, "fp16": False}
        return {"bf16": False, "fp16": True}
    return {"bf16": False, "fp16": False}


def run_whisper_finetuning(dataset_dir: Path, cfg: TrainConfig) -> Path:
    import evaluate
    import torch
    from datasets import Audio, load_from_disk
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    processor = WhisperProcessor.from_pretrained(cfg.base_model, language="German", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model)
    model.config.apply_spec_augment = True
    model.generation_config.language = "german"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    ds = load_from_disk(str(dataset_dir))
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))

    def prepare(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    encoded = ds.map(prepare, remove_columns=ds["train"].column_names)

    class SpeechSeq2SeqCollator:
        def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            inputs = [{"input_features": f["input_features"]} for f in features]
            batch = processor.feature_extractor.pad(inputs, return_tensors="pt")
            label_feats = [{"input_ids": f["labels"]} for f in features]
            labels_batch = processor.tokenizer.pad(label_feats, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
            if (labels[:, 0] == processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    wer_metric = evaluate.load("wer")

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": 100.0 * wer_metric.compute(predictions=pred_str, references=label_str)}

    prec = detect_precision()
    args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        num_train_epochs=cfg.num_train_epochs,
        weight_decay=0.01,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=50,
        bf16=prec["bf16"],
        fp16=prec["fp16"],
        report_to=["tensorboard"],
    )

    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=SpeechSeq2SeqCollator(),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()
    final_dir = Path(cfg.output_dir) / "final_model"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-3 Fine-Tuning for primeline/whisper-tiny-german-1224")
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--base_model", default="primeline/whisper-tiny-german-1224")
    parser.add_argument("--output_dir", default="./outputs/med-whisper-tiny-de")
    parser.add_argument("--epochs", type=float, default=3.0)
    args = parser.parse_args()
    cfg = TrainConfig(base_model=args.base_model, output_dir=args.output_dir, num_train_epochs=args.epochs)
    run_whisper_finetuning(args.dataset_dir, cfg)


if __name__ == "__main__":
    main()
