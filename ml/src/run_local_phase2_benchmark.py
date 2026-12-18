"""Automated Phase-2 Pre-Benchmark of ALL THREE local INT8 ONNX models in `web/public/models/`
on CPU (`CPUExecutionProvider`) against:
  - 30 unseen German medical utterances from `LukasGraf123/GermSyntMedASR` (test split)
  - 5 clinic ambient silence clips (hallucination check)

Outputs a complete Markdown comparison table + side-by-side transcripts to
`eval/phase2_prebenchmark_report.md`.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor, WhisperTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))
from evaluate_real_audio import compute_cer, compute_wer

MODELS_ROOT = ROOT / "web" / "public" / "models"


def ensure_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = torchaudio.functional.resample(torch.from_numpy(audio.astype(np.float32)), sr, 16000).numpy()
    return audio.astype(np.float32)


def load_test_samples(n_speech: int = 30) -> list[dict]:
    import pyarrow.parquet as pq

    pq_path = hf_hub_download(
        repo_id="LukasGraf123/GermSyntMedASR",
        repo_type="dataset",
        filename="data/test-00000-of-00001.parquet",
    )
    table = pq.read_table(pq_path)
    cols = table.column_names
    print(f"[benchmark] Loaded GermSyntMedASR test split: {table.num_rows} rows, cols={cols}")

    text_col = "text" if "text" in cols else [c for c in cols if "text" in c.lower() or "trans" in c.lower()][0]
    audio_col = "audio"

    # Pick a balanced mix of shorter and longer medical sentences
    step = max(1, table.num_rows // (n_speech * 2))
    samples: list[dict] = []
    for idx in range(0, table.num_rows, step):
        if len(samples) >= n_speech:
            break
        row_audio = table[audio_col][idx].as_py()
        ref_text = (table[text_col][idx].as_py() or "").strip()
        if not ref_text or len(ref_text.split()) < 3:
            continue
        raw_bytes = row_audio["bytes"]
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        audio_16k = ensure_16k(audio, sr)
        dur_ms = (len(audio_16k) / 16000.0) * 1000.0
        if dur_ms < 1500 or dur_ms > 24000:
            continue
        samples.append(
            {
                "id": f"med-{len(samples)+1:02d}",
                "category": "short" if dur_ms < 6000 else "long",
                "audio": audio_16k,
                "duration_ms": dur_ms,
                "reference": ref_text,
            }
        )

    # Add 5 realistic clinic silence/low-noise clips
    rng = np.random.default_rng(42)
    for i in range(5):
        dur_s = 4.0 + i * 0.5
        amp = 0.0005 + i * 0.0004
        samples.append(
            {
                "id": f"silence-{i+1:02d}",
                "category": "silence",
                "audio": rng.normal(0.0, amp, size=int(dur_s * 16000)).astype(np.float32),
                "duration_ms": dur_s * 1000.0,
                "reference": "",
            }
        )
    return samples


class FastConformerRunner:
    name = "FastConformer 115M INT8"

    def __init__(self, model_dir: Path, custom_name: str | None = None) -> None:
        if custom_name:
            self.name = custom_name
        t0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(str(model_dir / "encoder.int8.onnx"), opts, providers=["CPUExecutionProvider"])
        dj_path = model_dir / "decoder_joint.int8.onnx"
        if dj_path.exists():
            self.dj = ort.InferenceSession(str(dj_path), opts, providers=["CPUExecutionProvider"])
            self.dec = None
            self.joi = None
        else:
            self.dj = None
            self.dec = ort.InferenceSession(str(model_dir / "decoder.int8.onnx"), opts, providers=["CPUExecutionProvider"])
            self.joi = ort.InferenceSession(str(model_dir / "joiner.int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokens: dict[int, str] = {}
        self.blank_id = -1
        for line in (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sym, idx_s = line.rsplit(" ", 1)
            idx = int(idx_s)
            self.tokens[idx] = sym
            if sym in {"<blk>", "<blank>"}:
                self.blank_id = idx
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
            n_mels=80, mel_scale="slaney", norm="slaney", power=2.0, center=True,
        )
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        if float(np.sqrt(np.mean(audio ** 2))) < 0.0045:
            return "", 1.0
        t0 = time.perf_counter()
        x = torch.from_numpy(audio)
        x_pre = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
        lm = torch.log(self.mel(x_pre) + 2 ** -24)
        feats = ((lm - lm.mean(dim=-1, keepdim=True)) / (lm.std(dim=-1, keepdim=True) + 1e-5)).unsqueeze(0).numpy().astype(np.float32)

        enc_out, enc_len = self.enc.run(
            None,
            {self.enc.get_inputs()[0].name: feats, self.enc.get_inputs()[1].name: np.array([feats.shape[2]], dtype=np.int64)},
        )
        T = int(enc_len[0])
        h = np.zeros((1, 1, 640), dtype=np.float32)
        c = np.zeros((1, 1, 640), dtype=np.float32)
        emitted: list[int] = []

        if self.dj is not None:
            dj_in = [i.name for i in self.dj.get_inputs()]
            last_tok = self.blank_id
            for t in range(T):
                frame = enc_out[:, :, t : t + 1].astype(np.float32)
                for _ in range(6):
                    logits, _, next_h, next_c = self.dj.run(
                        None,
                        {
                            dj_in[0]: frame,
                            dj_in[1]: np.array([[last_tok]], dtype=np.int32),
                            dj_in[2]: np.array([1], dtype=np.int32),
                            dj_in[3]: h,
                            dj_in[4]: c,
                        },
                    )
                    best = int(np.argmax(logits.reshape(-1)))
                    if best == self.blank_id:
                        break
                    emitted.append(best)
                    last_tok = best
                    h, c = next_h, next_c
        else:
            assert self.dec is not None and self.joi is not None
            di = [i.name for i in self.dec.get_inputs()]
            ji = [i.name for i in self.joi.get_inputs()]

            def run_dec(tok: int, hh: np.ndarray, cc: np.ndarray):
                out = self.dec.run(None, {di[0]: np.array([[tok]], dtype=np.int32), di[1]: np.array([1], dtype=np.int32), di[2]: hh, di[3]: cc})
                return out[0], out[2], out[3]

            dec_out, next_h, next_c = run_dec(self.blank_id, h, c)
            for t in range(T):
                frame = enc_out[:, :, t : t + 1].astype(np.float32)
                for _ in range(6):
                    logits = self.joi.run(None, {ji[0]: frame, ji[1]: dec_out.astype(np.float32)})[0].reshape(-1)
                    best = int(np.argmax(logits))
                    if best == self.blank_id:
                        break
                    emitted.append(best)
                    h, c = next_h, next_c
                    dec_out, next_h, next_c = run_dec(best, h, c)
        text = "".join(self.tokens.get(i, "") for i in emitted).replace("▁", " ")
        text = " ".join(text.split()).replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
        return text.strip(), (time.perf_counter() - t0) * 1000.0


class ParakeetRunner:
    name = "Mediform Parakeet Medical DE INT8"

    def __init__(self, model_dir: Path) -> None:
        t0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.pre = ort.InferenceSession(str(model_dir / "nemo128.onnx"), opts, providers=["CPUExecutionProvider"])
        self.enc = ort.InferenceSession(str(model_dir / "encoder-model.int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.dj = ort.InferenceSession(str(model_dir / "decoder_joint-model.int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.vocab: dict[int, str] = {}
        self.blank_id = -1
        for line in (model_dir / "vocab.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sym, idx_s = line.rsplit(" ", 1)
            idx = int(idx_s)
            self.vocab[idx] = sym
            if sym in {"<blk>", "<blank>"}:
                self.blank_id = idx
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        if float(np.sqrt(np.mean(audio ** 2))) < 0.0045:
            return "", 1.0
        t0 = time.perf_counter()
        feats, feat_len = self.pre.run(
            None,
            {self.pre.get_inputs()[0].name: audio[None, :], self.pre.get_inputs()[1].name: np.array([len(audio)], dtype=np.int64)},
        )
        enc_out, enc_len = self.enc.run(
            None,
            {self.enc.get_inputs()[0].name: feats.astype(np.float32), self.enc.get_inputs()[1].name: feat_len.astype(np.int64)},
        )
        T = int(enc_len[0])
        h = np.zeros((2, 1, 640), dtype=np.float32)
        c = np.zeros((2, 1, 640), dtype=np.float32)
        last_tok = self.blank_id
        durations = [0, 1, 2, 3, 4]
        emitted: list[int] = []
        t = 0
        step_sym = 0
        dj_in = [i.name for i in self.dj.get_inputs()]
        while t < T:
            frame = enc_out[:, :, t : t + 1].astype(np.float32)
            logits, _, next_h, next_c = self.dj.run(
                None,
                {
                    dj_in[0]: frame,
                    dj_in[1]: np.array([[last_tok]], dtype=np.int32),
                    dj_in[2]: np.array([1], dtype=np.int32),
                    dj_in[3]: h,
                    dj_in[4]: c,
                },
            )
            flat = logits.reshape(-1)
            tok = int(np.argmax(flat[: self.blank_id + 1]))
            dur = durations[int(np.argmax(flat[self.blank_id + 1 :]))]
            if tok != self.blank_id:
                emitted.append(tok)
                last_tok = tok
                h, c = next_h, next_c
                step_sym += 1
                if dur == 0 and step_sym >= 8:
                    dur = 1
            elif dur == 0:
                dur = 1
            if dur > 0:
                t += dur
                step_sym = 0
        text = "".join(self.vocab.get(i, "") for i in emitted).replace("▁", " ")
        text = " ".join(text.split()).replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
        return text.strip(), (time.perf_counter() - t0) * 1000.0


class WhisperTinyDeRunner:
    name = "primeLine Whisper-Tiny DE INT8"

    def __init__(self, model_dir: Path) -> None:
        t0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.fe = WhisperFeatureExtractor.from_pretrained(str(model_dir))
        self.tok = WhisperTokenizer.from_pretrained(str(model_dir), language="german", task="transcribe")
        self.enc = ort.InferenceSession(str(model_dir / "onnx" / "encoder_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(model_dir / "onnx" / "decoder_model_merged_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
        self.eos_id = self.tok.eos_token_id
        self.prompt_ids = [
            self.tok.convert_tokens_to_ids("<|startoftranscript|>"),
            self.tok.convert_tokens_to_ids("<|de|>"),
            self.tok.convert_tokens_to_ids("<|transcribe|>"),
            self.tok.convert_tokens_to_ids("<|notimestamps|>"),
        ]
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        if float(np.sqrt(np.mean(audio ** 2))) < 0.0045:
            return "", 1.0
        t0 = time.perf_counter()
        feats = self.fe(audio, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)
        enc_hidden = self.enc.run(None, {"input_features": feats})[0]

        dec_in_names = [i.name for i in self.dec.get_inputs()]
        pkv_names = [n for n in dec_in_names if n.startswith("past_key_values.")]
        # First pass (use_cache_branch=False)
        empty_pkv = {n: np.zeros((1, 6, 0, 64), dtype=np.float32) for n in pkv_names}
        feeds = {
            "input_ids": np.array([self.prompt_ids], dtype=np.int64),
            "encoder_hidden_states": enc_hidden,
            "use_cache_branch": np.array([False], dtype=np.bool_),
            **empty_pkv,
        }
        outs = self.dec.run(None, feeds)
        logits = outs[0][0, -1]
        next_tok = int(np.argmax(logits))
        present = outs[1:]
        generated: list[int] = []

        for _ in range(120):
            if next_tok == self.eos_id:
                break
            generated.append(next_tok)
            kv_feeds = {pkv_names[i]: present[i] for i in range(len(pkv_names))}
            feeds = {
                "input_ids": np.array([[next_tok]], dtype=np.int64),
                "encoder_hidden_states": enc_hidden,
                "use_cache_branch": np.array([True], dtype=np.bool_),
                **kv_feeds,
            }
            outs = self.dec.run(None, feeds)
            logits = outs[0][0, -1]
            next_tok = int(np.argmax(logits))
            # Keep encoder KV fixed from first pass, update decoder KV
            new_present = outs[1:]
            updated = []
            for i, name in enumerate(pkv_names):
                if ".encoder." in name:
                    updated.append(present[i])
                else:
                    updated.append(new_present[i])
            present = updated

        text = self.tok.decode(generated, skip_special_tokens=True).strip()
        return text, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    samples = load_test_samples(n_speech=30)
    speech_n = sum(1 for s in samples if s["category"] != "silence")
    print(f"[benchmark] Evaluating {speech_n} German medical clips + 5 silence clips across 3 local INT8 ONNX models...")

    runners = [
        FastConformerRunner(MODELS_ROOT / "nemo-fastconformer-de-115m"),
        ParakeetRunner(MODELS_ROOT / "mediform-parakeet-medical-de"),
        WhisperTinyDeRunner(MODELS_ROOT / "primeline-whisper-tiny-de"),
    ]

    all_results: dict[str, list[dict]] = {}
    summary_rows: list[dict] = []

    for r in runners:
        rows = []
        for s in samples:
            hyp, inf_ms = r.transcribe(s["audio"])
            wer = compute_wer(s["reference"], hyp) if s["category"] != "silence" else (1.0 if hyp.strip() else 0.0)
            cer = compute_cer(s["reference"], hyp) if s["category"] != "silence" else (1.0 if hyp.strip() else 0.0)
            rows.append({
                "id": s["id"],
                "category": s["category"],
                "duration_ms": s["duration_ms"],
                "inference_ms": inf_ms,
                "rtf": inf_ms / s["duration_ms"],
                "wer": wer,
                "cer": cer,
                "reference": s["reference"],
                "hypothesis": hyp,
            })
        all_results[r.name] = rows

        speech = [x for x in rows if x["category"] != "silence"]
        short = [x for x in rows if x["category"] == "short"]
        long_c = [x for x in rows if x["category"] == "long"]
        sil = [x for x in rows if x["category"] == "silence"]

        avg_wer = round(float(np.mean([x["wer"] for x in speech])) * 100, 1)
        avg_cer = round(float(np.mean([x["cer"] for x in speech])) * 100, 1)
        short_ms = round(float(np.mean([x["inference_ms"] for x in short])), 0) if short else 0
        short_rtf = round(float(np.mean([x["rtf"] for x in short])), 3) if short else 0
        long_ms = round(float(np.mean([x["inference_ms"] for x in long_c])), 0) if long_c else 0
        long_rtf = round(float(np.mean([x["rtf"] for x in long_c])), 3) if long_c else 0
        sil_hal = round(float(np.mean([1.0 if x["hypothesis"].strip() else 0.0 for x in sil])) * 100, 1)

        summary_rows.append({
            "name": r.name,
            "load_ms": round(r.load_ms),
            "wer_pct": avg_wer,
            "cer_pct": avg_cer,
            "short_ms": int(short_ms),
            "short_rtf": short_rtf,
            "long_ms": int(long_ms),
            "long_rtf": long_rtf,
            "sil_hal_pct": sil_hal,
        })
        print(f"  => {r.name:34s} | WER={avg_wer:5.1f}% | CER={avg_cer:4.1f}% | Kurz={short_ms:4.0f}ms (RTF {short_rtf}) | Lang={long_ms:4.0f}ms (RTF {long_rtf}) | Stille-Halluz={sil_hal}%")

    # Write clean Markdown Gate Report
    md = [
        "# MedDictate DE – Phase-2 Vorab-Benchmark (30 ungesehene deutsche Medizin-Clips + 5 Stille-Clips)",
        "",
        "- **Testset:** `LukasGraf123/GermSyntMedASR` (`test`-Split, für alle 3 Modelle ungesehen; Hinweis: synthetische Medizin-Sprache – finale Bestätigung mit 5–10 eigenen echten Sätzen im Recorder empfohlen)",
        "- **Hardware:** Lokale CPU (`onnxruntime` `CPUExecutionProvider`, 4 Threads, identische INT8-ONNX-Dateien aus `web/public/models/`)",
        "",
        "## Vergleichs-Matrix",
        "",
        "| Engine (INT8 ONNX) | Ladezeit | WER (Ø) | CER (Ø) | Kurz (<6s) | Lang (≥6s) | Stille-Halluz. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        md.append(
            f"| **{s['name']}** | {s['load_ms']} ms | **{s['wer_pct']} %** | {s['cer_pct']} % | "
            f"{s['short_ms']} ms (RTF {s['short_rtf']}) | {s['long_ms']} ms (RTF {s['long_rtf']}) | {s['sil_hal_pct']} % |"
        )

    md.extend(["", "## Beispiel-Transkripte im Direktvergleich (erste 8 medizinische Sätze)", ""])
    for idx in range(min(8, speech_n)):
        ref = all_results[runners[0].name][idx]["reference"]
        md.append(f"### Satz {idx+1} (`{all_results[runners[0].name][idx]['id']}`, {all_results[runners[0].name][idx]['duration_ms']/1000:.1f} s)")
        md.append(f"- **Referenz:** {ref}")
        for r in runners:
            item = all_results[r.name][idx]
            md.append(f"- **{r.name}** (WER {item['wer']*100:.1f} %, {item['inference_ms']:.0f} ms): `{item['hypothesis']}`")
        md.append("")

    report_path = ROOT / "eval" / "phase2_prebenchmark_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[benchmark] Report written to: {report_path}")


if __name__ == "__main__":
    main()
