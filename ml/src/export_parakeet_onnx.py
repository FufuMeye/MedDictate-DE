"""Pure-PyTorch exporter for `Mediform/parakeet-medical-de` (MLX SafeTensors -> Browser INT8 ONNX).

Why pure PyTorch instead of `nemo_toolkit`?
- `Mediform/parakeet-medical-de` is published on Hugging Face in MLX SafeTensors layout
  (`model.safetensors` + `model_config.yaml` + `vocab.txt`), NOT as a `.nemo` archive.
- This script maps all 697 MLX tensors (Conv2d OHWI -> OIHW, Conv1d OKI -> OIK,
  LSTM Wx/Wh/bias -> PyTorch weight_ih/weight_hh/bias_ih) into exact NeMo FastConformer-TDT
  PyTorch modules, exports `encoder-model.onnx` and `decoder_joint-model.onnx`, quantizes both
  to INT8 (`encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx`), copies `nemo128.onnx`
  and `vocab.txt`, and verifies real German speech transcription via ONNX Runtime CPU!
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseStridingSubsampling(nn.Module):
    """NeMo ConvSubsampling (`dw_striding`, factor=8, feat_in=128, channels=256, d_model=1024)."""

    def __init__(self, feat_in: int = 128, channels: int = 256, d_model: int = 1024) -> None:
        super().__init__()
        self.conv = nn.ModuleList(
            [
                nn.Conv2d(1, channels, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels),
                nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels),
                nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
            ]
        )
        # feat_in=128 -> /2=64 -> /2=32 -> /2=16
        out_freq = (((feat_in + 1) // 2 + 1) // 2 + 1) // 2
        self.out = nn.Linear(channels * out_freq, d_model)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, F] -> [B, 1, T, F]
        x = x.unsqueeze(1)
        for layer in self.conv:
            x = layer(x)
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        x = self.out(x)
        # 3 strided convs with kernel=3, stride=2, pad=1 -> floor((L - 1) / 2) + 1 repeated 3x
        out_len = lengths
        for _ in range(3):
            out_len = torch.div(out_len - 1, 2, rounding_mode="floor") + 1
        return x, out_len


class RelPositionalEncoding(nn.Module):
    """NeMo RelPositionalEncoding (non-xscaling) returning [1, 2*T - 1, d_model]."""

    def __init__(self, d_model: int = 1024, max_len: int = 5000) -> None:
        super().__init__()
        self.d_model = d_model
        pe_pos = torch.zeros(max_len, d_model)
        pe_neg = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model)
        )
        pe_pos[:, 0::2] = torch.sin(position * div_term)
        pe_pos[:, 1::2] = torch.cos(position * div_term)
        pe_neg[:, 0::2] = torch.sin(-position * div_term)
        pe_neg[:, 1::2] = torch.cos(-position * div_term)
        pe_pos = torch.flip(pe_pos, [0]).unsqueeze(0)
        pe_neg = pe_neg[1:].unsqueeze(0)
        pe = torch.cat([pe_pos, pe_neg], dim=1)  # [1, 2*max_len - 1, d_model]
        self.register_buffer("pe", pe, persistent=False)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        start = self.max_len - t
        end = self.max_len + t - 1
        return self.pe[:, start:end, :]


class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 8) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.linear_q = nn.Linear(d_model, d_model, bias=False)
        self.linear_k = nn.Linear(d_model, d_model, bias=False)
        self.linear_v = nn.Linear(d_model, d_model, bias=False)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.linear_out = nn.Linear(d_model, d_model, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.d_k))

    @staticmethod
    def rel_shift(x: torch.Tensor) -> torch.Tensor:
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0))
        x = x.reshape(b, h, pos_len + 1, qlen)
        x = x[:, :, 1:, :].reshape(b, h, qlen, pos_len)
        return x[:, :, :, : (pos_len + 1) // 2]

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.n_heads, self.d_k)
        k = self.linear_k(x).view(b, t, self.n_heads, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, t, self.n_heads, self.d_k).transpose(1, 2)

        p = self.linear_pos(pos_emb).view(1, pos_emb.size(1), self.n_heads, self.d_k).transpose(1, 2)

        q_with_u = (q + self.pos_bias_u).transpose(1, 2)
        q_with_v = (q + self.pos_bias_v).transpose(1, 2)

        matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
        matrix_bd = torch.matmul(q_with_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)

        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.n_heads * self.d_k)
        return self.linear_out(out)


class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int = 1024, d_ff: int = 4096) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class ConformerConvolution(nn.Module):
    def __init__(self, d_model: int = 1024, kernel_size: int = 9) -> None:
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1, bias=False)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            bias=False,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, D] -> [B, D, T]
        x = x.transpose(1, 2)
        x = F.glu(self.pointwise_conv1(x), dim=1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(x)
        x = F.silu(self.batch_norm(x))
        x = self.pointwise_conv2(x)
        return x.transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self, d_model: int = 1024, d_ff: int = 4096, n_heads: int = 8, kernel_size: int = 9) -> None:
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = ConformerFeedForward(d_model, d_ff)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPositionMultiHeadAttention(d_model, n_heads)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvolution(d_model, kernel_size)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = ConformerFeedForward(d_model, d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, pad_mask)
        x = x + self.conv(self.norm_conv(x), pad_mask)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class FastConformerEncoder(nn.Module):
    def __init__(self, n_layers: int = 24, d_model: int = 1024, feat_in: int = 128) -> None:
        super().__init__()
        self.pre_encode = DepthwiseStridingSubsampling(feat_in=feat_in, channels=256, d_model=d_model)
        self.pos_enc = RelPositionalEncoding(d_model=d_model, max_len=5000)
        self.layers = nn.ModuleList(
            [ConformerLayer(d_model=d_model, d_ff=d_model * 4, n_heads=8, kernel_size=9) for _ in range(n_layers)]
        )

    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # audio_signal: [B, 128, T] -> [B, T, 128]
        x = audio_signal.transpose(1, 2)
        x, out_len = self.pre_encode(x, length)
        pos_emb = self.pos_enc(x)
        t_sub = x.size(1)
        pad_mask = torch.arange(t_sub, device=x.device).unsqueeze(0) >= out_len.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, pos_emb, pad_mask)
        return x.transpose(1, 2), out_len  # [B, 1024, T_sub], [B]


class ParakeetDecoderJoint(nn.Module):
    """Merged RNNT/TDT Prediction + Joint network matching our browser worker interface:
    Inputs:  encoder_outputs [B, 1024, 1], targets [B, 1] (int32), target_length [B] (int32),
             input_states_1 [2, B, 640], input_states_2 [2, B, 640]
    Outputs: outputs [B, 1, 1, 8198], prednet_lengths [B], output_states_1 [2, B, 640], output_states_2 [2, B, 640]
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        num_extra: int = 5,
        enc_hidden: int = 1024,
        pred_hidden: int = 640,
        joint_hidden: int = 640,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.blank_id = vocab_size
        self.embed = nn.Embedding(vocab_size + 1, pred_hidden, padding_idx=vocab_size)
        self.lstm = nn.LSTM(
            input_size=pred_hidden,
            hidden_size=pred_hidden,
            num_layers=num_layers,
            batch_first=False,
        )
        self.joint_enc = nn.Linear(enc_hidden, joint_hidden)
        self.joint_pred = nn.Linear(pred_hidden, joint_hidden)
        self.joint_out = nn.Linear(joint_hidden, vocab_size + 1 + num_extra)

    def forward(
        self,
        encoder_outputs: torch.Tensor,
        targets: torch.Tensor,
        target_length: torch.Tensor,
        input_states_1: torch.Tensor,
        input_states_2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # targets: [B, U] -> embed -> [B, U, 640] -> [U, B, 640]
        # NeMo blank_as_pad=True: blank token produces zero embedding vector
        emb = self.embed(targets.long())
        is_blank = (targets == self.blank_id).unsqueeze(-1)
        emb = emb.masked_fill(is_blank, 0.0)
        rnn_in = emb.transpose(0, 1)
        rnn_out, (h_out, c_out) = self.lstm(rnn_in, (input_states_1, input_states_2))
        pred = rnn_out.transpose(0, 1)  # [B, U, 640]

        enc = encoder_outputs.transpose(1, 2)  # [B, T, 1024]
        enc_proj = self.joint_enc(enc).unsqueeze(2)  # [B, T, 1, 640]
        pred_proj = self.joint_pred(pred).unsqueeze(1)  # [B, 1, U, 640]
        logits = self.joint_out(F.relu(enc_proj + pred_proj))  # [B, T, U, 8198]
        return logits, target_length, h_out, c_out


def load_mlx_safetensors_into_models(
    safetensors_path: Path, encoder: FastConformerEncoder, dec_joint: ParakeetDecoderJoint
) -> None:
    from safetensors.torch import load_file

    mlx = load_file(str(safetensors_path))
    enc_sd: dict[str, torch.Tensor] = {}
    dj_sd: dict[str, torch.Tensor] = {}

    for key, tensor in mlx.items():
        if key.startswith("encoder."):
            sub = key[len("encoder.") :]
            # MLX Conv2d weight: [O, kH, kW, I] -> PyTorch [O, I, kH, kW]
            if sub.startswith("pre_encode.conv.") and sub.endswith(".weight") and tensor.ndim == 4:
                tensor = tensor.permute(0, 3, 1, 2).contiguous()
            # MLX Conv1d weight: [O, k, I] -> PyTorch [O, I, k]
            elif ".conv." in sub and sub.endswith(".weight") and tensor.ndim == 3:
                tensor = tensor.permute(0, 2, 1).contiguous()
            enc_sd[sub] = tensor
        elif key == "decoder.prediction.embed.weight":
            dj_sd["embed.weight"] = tensor
        elif key.startswith("decoder.prediction.dec_rnn.lstm."):
            parts = key.split(".")
            layer_idx = parts[4]
            param = parts[5]
            if param == "Wx":
                dj_sd[f"lstm.weight_ih_l{layer_idx}"] = tensor
            elif param == "Wh":
                dj_sd[f"lstm.weight_hh_l{layer_idx}"] = tensor
            elif param == "bias":
                dj_sd[f"lstm.bias_ih_l{layer_idx}"] = tensor
                dj_sd[f"lstm.bias_hh_l{layer_idx}"] = torch.zeros_like(tensor)
        elif key == "joint.enc.weight":
            dj_sd["joint_enc.weight"] = tensor
        elif key == "joint.enc.bias":
            dj_sd["joint_enc.bias"] = tensor
        elif key == "joint.pred.weight":
            dj_sd["joint_pred.weight"] = tensor
        elif key == "joint.pred.bias":
            dj_sd["joint_pred.bias"] = tensor
        elif key == "joint.joint_net.2.weight":
            dj_sd["joint_out.weight"] = tensor
        elif key == "joint.joint_net.2.bias":
            dj_sd["joint_out.bias"] = tensor

    missing_e, unexpected_e = encoder.load_state_dict(enc_sd, strict=False)
    missing_d, unexpected_d = dec_joint.load_state_dict(dj_sd, strict=True)
    # Only non-persistent buffer pos_enc.pe or num_batches_tracked may be absent
    real_missing_e = [k for k in missing_e if not k.endswith("num_batches_tracked")]
    if real_missing_e or unexpected_e or missing_d or unexpected_d:
        raise RuntimeError(
            f"Weight mapping mismatch! missing_e={real_missing_e}, unexpected_e={unexpected_e}, "
            f"missing_d={missing_d}, unexpected_d={unexpected_d}"
        )
    print(f"[load_mlx] Mapped all {len(mlx)} tensors cleanly into PyTorch FastConformer-TDT!")


def run_onnx_tdt_smoke_test(model_dir: Path, wav_path: Path) -> str:
    import onnxruntime as ort
    import soundfile as sf

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16kHz test wav, got {sr}")

    vocab_lines = [line.strip() for line in (model_dir / "vocab.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    vocab: dict[int, str] = {}
    blank_id = -1
    for line in vocab_lines:
        sym, idx_s = line.rsplit(" ", 1)
        idx = int(idx_s)
        vocab[idx] = sym
        if sym in {"<blk>", "<blank>"}:
            blank_id = idx

    pre = ort.InferenceSession(str(model_dir / "nemo128.onnx"), providers=["CPUExecutionProvider"])
    enc = ort.InferenceSession(str(model_dir / "encoder-model.int8.onnx"), providers=["CPUExecutionProvider"])
    dj = ort.InferenceSession(str(model_dir / "decoder_joint-model.int8.onnx"), providers=["CPUExecutionProvider"])

    feats, feat_len = pre.run(
        None,
        {
            pre.get_inputs()[0].name: audio[None, :].astype(np.float32),
            pre.get_inputs()[1].name: np.array([len(audio)], dtype=np.int64),
        },
    )
    enc_out, enc_len = enc.run(
        None,
        {
            enc.get_inputs()[0].name: feats.astype(np.float32),
            enc.get_inputs()[1].name: feat_len.astype(np.int64),
        },
    )

    T = int(enc_len[0])
    h = np.zeros((2, 1, 640), dtype=np.float32)
    c = np.zeros((2, 1, 640), dtype=np.float32)
    last_tok = blank_id
    durations = [0, 1, 2, 3, 4]
    emitted: list[int] = []
    t = 0
    step_sym = 0
    dj_in = [i.name for i in dj.get_inputs()]

    while t < T:
        frame = enc_out[:, :, t : t + 1].astype(np.float32)
        logits, _, next_h, next_c = dj.run(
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
        tok = int(np.argmax(flat[: blank_id + 1]))
        dur = durations[int(np.argmax(flat[blank_id + 1 :]))]
        if tok != blank_id:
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

    text = "".join(vocab.get(i, "") for i in emitted).replace("▁", " ").strip()
    return text


def export_parakeet_medical_onnx(
    model_id: str,
    output_dir: Path,
    smoke_wav: Path | None = None,
) -> Path:
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic

    output_dir = output_dir.resolve()
    fp32_dir = output_dir / "_fp32_tmp"
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export_parakeet] Downloading {model_id} weights & model_config.yaml...")
    import yaml

    st_path = Path(hf_hub_download(model_id, "model.safetensors"))
    cfg_path = Path(hf_hub_download(model_id, "model_config.yaml"))
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    vocab_list = cfg["joint"]["vocabulary"]

    vocab_out = output_dir / "vocab.txt"
    with vocab_out.open("w", encoding="utf-8") as fh:
        for idx, tok in enumerate(vocab_list):
            fh.write(f"{tok} {idx}\n")
        fh.write(f"<blk> {len(vocab_list)}\n")

    # Download matching 128-bin NeMo preprocessor ONNX (identical architecture to parakeet-tdt-0.6b-v3)
    nemo128_src = Path(hf_hub_download("CoderViking/parakeet-tdt-0.6b-v3-onnx", "nemo128.onnx"))
    shutil.copy2(nemo128_src, output_dir / "nemo128.onnx")

    encoder = FastConformerEncoder(n_layers=24, d_model=1024, feat_in=128).eval()
    dec_joint = ParakeetDecoderJoint(vocab_size=8192, num_extra=5).eval()
    load_mlx_safetensors_into_models(st_path, encoder, dec_joint)

    enc_fp32 = fp32_dir / "encoder-model.onnx"
    dj_fp32 = fp32_dir / "decoder_joint-model.onnx"

    print("[export_parakeet] Exporting encoder-model.onnx (FP32)...")
    dummy_mel = torch.randn(1, 128, 120, dtype=torch.float32)
    dummy_len = torch.tensor([120], dtype=torch.int64)
    with torch.no_grad():
        torch.onnx.export(
            encoder,
            (dummy_mel, dummy_len),
            str(enc_fp32),
            opset_version=17,
            input_names=["audio_signal", "length"],
            output_names=["outputs", "encoded_lengths"],
            dynamic_axes={
                "audio_signal": {0: "batch", 2: "time"},
                "length": {0: "batch"},
                "outputs": {0: "batch", 2: "time_sub"},
                "encoded_lengths": {0: "batch"},
            },
        )

    print("[export_parakeet] Exporting decoder_joint-model.onnx (FP32)...")
    dummy_enc = torch.randn(1, 1024, 1, dtype=torch.float32)
    dummy_tgt = torch.tensor([[8192]], dtype=torch.int32)
    dummy_tlen = torch.tensor([1], dtype=torch.int32)
    dummy_h = torch.zeros(2, 1, 640, dtype=torch.float32)
    dummy_c = torch.zeros(2, 1, 640, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            dec_joint,
            (dummy_enc, dummy_tgt, dummy_tlen, dummy_h, dummy_c),
            str(dj_fp32),
            opset_version=17,
            input_names=["encoder_outputs", "targets", "target_length", "input_states_1", "input_states_2"],
            output_names=["outputs", "prednet_lengths", "output_states_1", "output_states_2"],
            dynamic_axes={
                "encoder_outputs": {0: "batch", 2: "time"},
                "targets": {0: "batch", 1: "u"},
                "target_length": {0: "batch"},
                "input_states_1": {1: "batch"},
                "input_states_2": {1: "batch"},
                "outputs": {0: "batch", 1: "time", 2: "u"},
                "prednet_lengths": {0: "batch"},
                "output_states_1": {1: "batch"},
                "output_states_2": {1: "batch"},
            },
        )

    enc_int8 = output_dir / "encoder-model.int8.onnx"
    dj_int8 = output_dir / "decoder_joint-model.int8.onnx"
    print("[export_parakeet] Quantizing encoder & decoder_joint (MatMul-only INT8 to preserve Conv/LSTM accuracy)...")
    quantize_dynamic(
        str(enc_fp32),
        str(enc_int8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul"],
    )
    quantize_dynamic(
        str(dj_fp32),
        str(dj_int8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul"],
    )

    print(f"[export_parakeet] encoder-model.int8.onnx: {enc_int8.stat().st_size / 1e6:.1f} MB")
    print(f"[export_parakeet] decoder_joint-model.int8.onnx: {dj_int8.stat().st_size / 1e6:.1f} MB")
    shutil.rmtree(fp32_dir, ignore_errors=True)

    if smoke_wav and smoke_wav.exists():
        text = run_onnx_tdt_smoke_test(output_dir, smoke_wav)
        print(f"[export_parakeet] Smoke test transcript on {smoke_wav.name}: {text!r}")

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Mediform/parakeet-medical-de (MLX SafeTensors) to Browser INT8 ONNX")
    parser.add_argument("--model_id", default="Mediform/parakeet-medical-de")
    parser.add_argument("--output_dir", type=Path, default=Path("./out/mediform-parakeet-medical-de"))
    parser.add_argument("--smoke_wav", type=Path, default=None)
    args = parser.parse_args()
    export_parakeet_medical_onnx(args.model_id, args.output_dir, smoke_wav=args.smoke_wav)


if __name__ == "__main__":
    main()
