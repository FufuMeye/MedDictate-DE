"""Empirical Before/After Benchmark for the 2025/2026 SOTA Browser Upgrade:
  - Decoding-time BPE Token-Trie Hotword Biasing (Modified Beam Search, Beam=4, 651 German INN drugs)
  - Full German Clinical ITN (`web/src/postprocess/germanItn.ts`) + LASA-safe Post-Processor

Evaluates on the user's 14 real recordings (`eval/recordings/`), calling the EXACT compiled
TypeScript `runMedicalPostProcess()` pipeline via Node + esbuild so numbers match the browser 1:1.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from evaluate_real_audio import evaluate_prediction, summarize_results
from run_local_phase2_benchmark import FastConformerRunner, ParakeetRunner, ensure_16k

TDT_DURATIONS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# 1. Exact Python mirror of `web/src/engines/hotwordTrie.ts`
# ---------------------------------------------------------------------------

def get_default_medical_hotwords() -> list[str]:
    data = json.loads((ROOT / "ml" / "lexicon" / "arzneistoffe_de_v2.json").read_text(encoding="utf-8"))
    raw = (
        data.get("primary_substances", [])
        + data.get("additional_representatives", [])
        + data.get("combinations", [])
        + data.get("vaccines", [])
        + [
            "Metoprololsuccinat", "Metoprololtartrat", "Marcumar",
            "Eliquis", "Xarelto", "Lixiana", "Entresto", "Jardiance", "Forxiga",
        ]
    )
    import re
    words: set[str] = set()
    for entry in raw:
        for part in re.split(r"[+/()]+", entry.strip()):
            for w in part.strip().split():
                tok = w.strip("-–")
                if len(tok) >= 5 and re.match(r"^[A-Za-zÄÖÜäöüß0-9-]+$", tok):
                    words.add(tok)
    return sorted(words)


@dataclass
class TrieNode:
    id: int
    depth: int
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    is_terminal: bool = False
    word: str | None = None


class HotwordTriePy:
    def __init__(
        self,
        vocab_map: dict[int, str],
        words: list[str],
        step_boost: float = 0.65,
        terminal_boost: float = 0.40,
        max_word_boost: float = 2.6,
    ) -> None:
        self.step_boost = step_boost
        self.terminal_boost = terminal_boost
        self.max_word_boost = max_word_boost
        self.root = TrieNode(id=0, depth=0)
        next_id = 1

        token_to_id: dict[str, int] = {}
        max_len = 1
        for idx, sym in vocab_map.items():
            if not sym or sym.startswith("<"):
                continue
            if sym not in token_to_id:
                token_to_id[sym] = idx
                max_len = max(max_len, len(sym))

        def encode_greedy(w: str) -> list[int] | None:
            txt = "▁" + w.strip()
            ids: list[int] = []
            pos = 0
            while pos < len(txt):
                matched = None
                mlen = 0
                for end in range(min(len(txt), pos + max_len), pos, -1):
                    sub = txt[pos:end]
                    if sub in token_to_id:
                        matched = token_to_id[sub]
                        mlen = end - pos
                        break
                if matched is None:
                    return None
                ids.append(matched)
                pos += mlen
            return ids or None

        indexed = 0
        for raw_w in words:
            clean = raw_w.strip()
            if len(clean) < 5:
                continue
            variants = [clean]
            if clean.lower() != clean:
                variants.append(clean.lower())
            added = False
            for var in variants:
                ids = encode_greedy(var)
                if not ids or (len(ids) == 1 and len(var) < 6):
                    continue
                cur = self.root
                for i, tid in enumerate(ids):
                    if tid not in cur.children:
                        cur.children[tid] = TrieNode(id=next_id, depth=i + 1)
                        next_id += 1
                    cur = cur.children[tid]
                cur.is_terminal = True
                cur.word = clean
                added = True
            if added:
                indexed += 1
        self.indexed_count = indexed

    def step(self, node: TrieNode, accum: float, tok: int) -> tuple[TrieNode, float, float]:
        child = node.children.get(tok)
        if child is not None:
            rem = max(0.0, self.max_word_boost - accum)
            g_step = min(self.step_boost, rem)
            n_acc = accum + g_step
            if child.is_terminal:
                g_term = min(self.terminal_boost, max(0.0, self.max_word_boost - n_acc))
                stay = child if child.children else self.root
                return stay, g_step + g_term, 0.0
            return child, g_step, n_acc

        refund = -accum
        if node is not self.root:
            r_child = self.root.children.get(tok)
            if r_child is not None:
                g_step = min(self.step_boost, self.max_word_boost)
                if r_child.is_terminal:
                    g_term = min(self.terminal_boost, max(0.0, self.max_word_boost - g_step))
                    stay = r_child if r_child.children else self.root
                    return stay, refund + g_step + g_term, 0.0
                return r_child, refund + g_step, g_step

        return self.root, refund, 0.0


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    ex = np.exp(x - m)
    return (x - m) - math.log(float(np.sum(ex)))


def _collect_candidates(
    lp: np.ndarray,
    blank_id: int,
    trie: HotwordTriePy,
    node: TrieNode,
    k: int = 4,
) -> list[int]:
    # Top-k excluding blank
    arr = lp.copy()
    arr[blank_id] = -1e9
    top_ids = np.argpartition(arr, -k)[-k:].tolist()
    top_ids.sort(key=lambda idx: float(lp[idx]), reverse=True)
    seen = set(top_ids)
    thresh = -3.2 if node is trie.root else -4.5
    for cid in node.children.keys():
        if cid != blank_id and cid < len(lp) and float(lp[cid]) >= thresh and cid not in seen:
            seen.add(cid)
            top_ids.append(cid)
    return top_ids


def detokenize(ids: list[int], vocab: dict[int, str]) -> str:
    txt = "".join(vocab.get(i, "") for i in ids if not vocab.get(i, "").startswith("<")).replace("▁", " ")
    return " ".join(txt.split()).replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!").strip()


# ---------------------------------------------------------------------------
# 2. Beam-4 + Trie decoders mirroring our Web Workers 1:1
# ---------------------------------------------------------------------------

def transcribe_parakeet_beam_trie(
    runner: ParakeetRunner,
    trie: HotwordTriePy,
    audio: np.ndarray,
    beam_size: int = 4,
) -> tuple[str, float]:
    if float(np.sqrt(np.mean(audio ** 2))) < 0.0045:
        return "", 1.0
    t0 = time.perf_counter()
    feats, feat_len = runner.pre.run(
        None,
        {runner.pre.get_inputs()[0].name: audio[None, :], runner.pre.get_inputs()[1].name: np.array([len(audio)], dtype=np.int64)},
    )
    enc_out, enc_len = runner.enc.run(
        None,
        {runner.enc.get_inputs()[0].name: feats.astype(np.float32), runner.enc.get_inputs()[1].name: feat_len.astype(np.int64)},
    )
    T = int(enc_len[0])
    dj_in = [i.name for i in runner.dj.get_inputs()]
    vocab_size = runner.blank_id + 1

    # beam tuple: (score, emitted_tuple, last_tok, h, c, trie_node, accum)
    init_h = np.zeros((2, 1, 640), dtype=np.float32)
    init_c = np.zeros((2, 1, 640), dtype=np.float32)
    buckets: list[list[tuple]] = [[] for _ in range(T + 1)]
    buckets[0].append((0.0, (), runner.blank_id, init_h, init_c, trie.root, 0.0))

    def prune(beams: list[tuple], k: int) -> list[tuple]:
        best: dict[tuple, tuple] = {}
        for b in beams:
            key = b[1]
            if key not in best or b[0] > best[key][0]:
                best[key] = b
        return sorted(best.values(), key=lambda x: x[0], reverse=True)[:k]

    for t in range(T):
        if not buckets[t]:
            continue
        frontier = prune(buckets[t], beam_size)
        buckets[t] = []
        frame = enc_out[:, :, t : t + 1].astype(np.float32)

        for sym in range(6):
            if not frontier:
                break
            next_frontier: list[tuple] = []
            for score, emitted, last_tok, h, c, node, accum in frontier:
                logits, _, out_h, out_c = runner.dj.run(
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
                lp = _log_softmax(flat[:vocab_size])
                dur_logits = flat[vocab_size : vocab_size + 5]
                dur_lp = _log_softmax(dur_logits)
                dur_idx = int(np.argmax(dur_logits))
                best_dur = TDT_DURATIONS[dur_idx]
                best_dur_lp = float(dur_lp[dur_idx])

                argmax_tok = int(np.argmax(lp))
                blank_lp = float(lp[runner.blank_id])
                if blank_lp > -3.5:
                    b_step = (1 if best_dur == 0 else best_dur) if argmax_tok == runner.blank_id else 1
                    b_dur_lp = best_dur_lp if argmax_tok == runner.blank_id else float(dur_lp[1])
                    buckets[min(T, t + b_step)].append((score + blank_lp + b_dur_lp, emitted, last_tok, h, c, node, accum))

                if blank_lp > -0.04:
                    if node is trie.root or not any(float(lp[cid]) >= -4.2 for cid in node.children if cid < vocab_size):
                        continue

                for tok in _collect_candidates(lp, runner.blank_id, trie, node):
                    tok_lp = float(lp[tok])
                    if tok_lp < -5.5:
                        continue
                    n_node, delta, n_acc = trie.step(node, accum, tok)
                    child = (score + tok_lp + best_dur_lp + delta, emitted + (tok,), tok, out_h, out_c, n_node, n_acc)
                    if best_dur == 0 and sym < 5:
                        next_frontier.append(child)
                    else:
                        step = 1 if best_dur == 0 else best_dur
                        buckets[min(T, t + step)].append(child)
            frontier = prune(next_frontier, beam_size)

        for b in frontier:
            buckets[min(T, t + 1)].append(b)

    finished = prune(buckets[T], beam_size * 2)
    best_b = max(finished, key=lambda b: b[0] - b[6]) if finished else None
    text = detokenize(list(best_b[1]), runner.vocab) if best_b else ""
    return text, (time.perf_counter() - t0) * 1000.0


def transcribe_fastconformer_beam_trie(
    runner: FastConformerRunner,
    trie: HotwordTriePy,
    audio: np.ndarray,
    beam_size: int = 4,
) -> tuple[str, float]:
    if float(np.sqrt(np.mean(audio ** 2))) < 0.0045:
        return "", 1.0
    t0 = time.perf_counter()
    x = torch.from_numpy(audio)
    x_pre = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
    lm = torch.log(runner.mel(x_pre) + 2 ** -24)
    feats = ((lm - lm.mean(dim=-1, keepdim=True)) / (lm.std(dim=-1, keepdim=True) + 1e-5)).unsqueeze(0).numpy().astype(np.float32)

    enc_out, enc_len = runner.enc.run(
        None,
        {runner.enc.get_inputs()[0].name: feats, runner.enc.get_inputs()[1].name: np.array([feats.shape[2]], dtype=np.int64)},
    )
    T = int(enc_len[0])
    init_h = np.zeros((1, 1, 640), dtype=np.float32)
    init_c = np.zeros((1, 1, 640), dtype=np.float32)

    def prune(beams: list[tuple], k: int) -> list[tuple]:
        best: dict[tuple, tuple] = {}
        for b in beams:
            key = b[1]
            if key not in best or b[0] > best[key][0]:
                best[key] = b
        return sorted(best.values(), key=lambda x: x[0], reverse=True)[:k]

    if runner.dj is not None:
        dj_in = [i.name for i in runner.dj.get_inputs()]
        active = [(0.0, (), runner.blank_id, init_h, init_c, trie.root, 0.0)]
        for t in range(T):
            frame = enc_out[:, :, t : t + 1].astype(np.float32)
            completed: list[tuple] = []
            frontier = active
            for sym in range(5):
                if not frontier:
                    break
                next_f: list[tuple] = []
                for score, emitted, last_tok, h, c, node, accum in frontier:
                    logits, _, out_h, out_c = runner.dj.run(
                        None,
                        {
                            dj_in[0]: frame,
                            dj_in[1]: np.array([[last_tok]], dtype=np.int32),
                            dj_in[2]: np.array([1], dtype=np.int32),
                            dj_in[3]: h,
                            dj_in[4]: c,
                        },
                    )
                    lp = _log_softmax(logits.reshape(-1))
                    blank_lp = float(lp[runner.blank_id])
                    if blank_lp > -3.5:
                        completed.append((score + blank_lp, emitted, last_tok, h, c, node, accum))
                    if sym >= 4:
                        continue
                    if blank_lp > -0.04:
                        if node is trie.root or not any(float(lp[cid]) >= -4.2 for cid in node.children if cid < len(lp)):
                            continue
                    for tok in _collect_candidates(lp, runner.blank_id, trie, node):
                        tok_lp = float(lp[tok])
                        if tok_lp < -5.5:
                            continue
                        n_node, delta, n_acc = trie.step(node, accum, tok)
                        next_f.append((score + tok_lp + delta, emitted + (tok,), tok, out_h, out_c, n_node, n_acc))
                frontier = prune(next_f, beam_size)
            completed.extend(frontier)
            active = prune(completed, beam_size)
        best_b = max(active, key=lambda b: b[0] - b[6]) if active else None
        return (detokenize(list(best_b[1]), runner.tokens) if best_b else ""), (time.perf_counter() - t0) * 1000.0
    else:
        assert runner.dec is not None and runner.joi is not None
        di = [i.name for i in runner.dec.get_inputs()]
        ji = [i.name for i in runner.joi.get_inputs()]

        def run_dec(tok: int, hh: np.ndarray, cc: np.ndarray):
            out = runner.dec.run(None, {di[0]: np.array([[tok]], dtype=np.int32), di[1]: np.array([1], dtype=np.int32), di[2]: hh, di[3]: cc})
            return out[0], out[2], out[3]

        d0, nh0, nc0 = run_dec(runner.blank_id, init_h, init_c)
        # (score, emitted, last_tok, h, c, node, accum, dec_out, next_h, next_c)
        active = [(0.0, (), runner.blank_id, init_h, init_c, trie.root, 0.0, d0, nh0, nc0)]
        for t in range(T):
            frame = enc_out[:, :, t : t + 1].astype(np.float32)
            completed = []
            frontier = active
            for sym in range(5):
                if not frontier:
                    break
                next_f = []
                for score, emitted, last_tok, h, c, node, accum, dec_out, next_h, next_c in frontier:
                    logits = runner.joi.run(None, {ji[0]: frame, ji[1]: dec_out.astype(np.float32)})[0].reshape(-1)
                    lp = _log_softmax(logits)
                    blank_lp = float(lp[runner.blank_id])
                    if blank_lp > -3.5:
                        completed.append((score + blank_lp, emitted, last_tok, h, c, node, accum, dec_out, next_h, next_c))
                    if sym >= 4:
                        continue
                    if blank_lp > -0.04:
                        if node is trie.root or not any(float(lp[cid]) >= -4.2 for cid in node.children if cid < len(lp)):
                            continue
                    for tok in _collect_candidates(lp, runner.blank_id, trie, node):
                        tok_lp = float(lp[tok])
                        if tok_lp < -5.5:
                            continue
                        n_node, delta, n_acc = trie.step(node, accum, tok)
                        next_f.append((score + tok_lp + delta, emitted + (tok,), tok, next_h, next_c, n_node, n_acc, None, None, None))
                pruned = prune(next_f, beam_size)
                expanded = []
                for score, emitted, last_tok, h, c, node, accum, _, _, _ in pruned:
                    dv, nh, nc = run_dec(last_tok, h, c)
                    expanded.append((score, emitted, last_tok, h, c, node, accum, dv, nh, nc))
                frontier = expanded
            completed.extend(frontier)
            active = prune(completed, beam_size)
        best_b = max(active, key=lambda b: b[0] - b[6]) if active else None
        return (detokenize(list(best_b[1]), runner.tokens) if best_b else ""), (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 3. Call the REAL TypeScript `runMedicalPostProcess` via esbuild + Node!
# ---------------------------------------------------------------------------

def run_real_ts_postprocess(texts: list[str]) -> list[str]:
    web_dir = ROOT / "web"
    with tempfile.TemporaryDirectory() as td:
        bundle_path = Path(td) / "postproc.mjs"
        esbuild_bin = web_dir / "node_modules" / ".bin" / "esbuild.cmd"
        subprocess.run(
            [
                str(esbuild_bin),
                str(web_dir / "src" / "postprocess" / "pipeline.ts"),
                "--bundle",
                "--platform=node",
                "--format=esm",
                f"--outfile={bundle_path}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        runner_js = Path(td) / "run.mjs"
        runner_js.write_text(
            f"""import fs from 'node:fs';
import {{ runMedicalPostProcess, DEFAULT_POSTPROCESS_OPTIONS }} from {json.dumps(bundle_path.as_uri())};
const inputs = JSON.parse(fs.readFileSync(0, 'utf8'));
const outputs = inputs.map((t) => runMedicalPostProcess(t, DEFAULT_POSTPROCESS_OPTIONS).formattedText);
process.stdout.write(JSON.stringify(outputs));
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["node", str(runner_js)],
            input=json.dumps(texts).encode("utf-8"),
            capture_output=True,
            check=True,
        )
        return json.loads(res.stdout.decode("utf-8"))


def main() -> None:
    prompts = json.loads((ROOT / "eval" / "real_eval_prompts_de.json").read_text(encoding="utf-8"))["prompts"]
    rec_dir = ROOT / "eval" / "recordings"
    clips = []
    for p in prompts:
        wav = rec_dir / f"{p['id']}.wav"
        if wav.exists():
            arr, sr = sf.read(str(wav), dtype="float32")
            arr16 = ensure_16k(arr, sr)
            clips.append((p, arr16, (len(arr16) / 16000.0) * 1000.0))
    print(f"Geladene echte Arzt-Aufnahmen: {len(clips)}")

    hotwords = get_default_medical_hotwords()
    print(f"Geladene BPE-Trie-Arzneistoffe: {len(hotwords)}")

    models = [
        ("Mediform Parakeet Medical DE (933 MB MatMul-INT8)", "parakeet", ROOT / "web/public/models/mediform-parakeet-medical-de"),
        ("FastConformer 115M Baseline (136 MB INT8)", "fastconformer", ROOT / "web/public/models/_baseline_nemo-fastconformer-de-115m"),
    ]

    report_lines = [
        "# MedDictate DE – SOTA-Upgrade-Benchmark (Beam-4 + 651-Arzneistoff-Trie + Deutsches ITN)\n",
        f"- **Testdaten:** Deine {len(clips)} echten Mikrofon-Aufnahmen (`eval/recordings/`)",
        "- **Post-Processor:** 100 % echte TypeScript-Browser-Pipeline (`germanItn.ts` + `clinicalFormatting.ts` + `fuzzyDrugMatcher.ts`)",
        "",
        "| Modell & Decoder-Modus | WER (%) | CER (%) | Med-Begriff-Recall (%) | Dosier-Genauigkeit (%) | Long-RTF (CPU) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    details = []
    for label, kind, mdir in models:
        print(f"\n=== {label} ===")
        if kind == "parakeet":
            runner = ParakeetRunner(mdir)
            trie = HotwordTriePy(runner.vocab, hotwords)
        else:
            runner = FastConformerRunner(mdir, custom_name=label)
            trie = HotwordTriePy(runner.tokens, hotwords)
        print(f"  Trie indiziert: {trie.indexed_count} deutsche Arzneistoffe")

        # Mode A: Greedy + Real TS Post-Process (incl. new germanItn.ts)
        greedy_raw = []
        greedy_ms = []
        for p, audio, _ in clips:
            txt, ms = runner.transcribe(audio)
            greedy_raw.append(txt)
            greedy_ms.append(ms)
        greedy_post = run_real_ts_postprocess(greedy_raw)
        g_evals = [evaluate_prediction(p, post, dur_ms, ms) for (p, _, dur_ms), post, ms in zip(clips, greedy_post, greedy_ms)]
        g_sum = summarize_results(f"{label} [Greedy + ITN/Post]", g_evals)

        # Mode B: Beam-4 + 651-Drug BPE Token-Trie + Real TS Post-Process
        beam_raw = []
        beam_ms = []
        for p, audio, _ in clips:
            if kind == "parakeet":
                txt, ms = transcribe_parakeet_beam_trie(runner, trie, audio, beam_size=4)
            else:
                txt, ms = transcribe_fastconformer_beam_trie(runner, trie, audio, beam_size=4)
            beam_raw.append(txt)
            beam_ms.append(ms)
        beam_post = run_real_ts_postprocess(beam_raw)
        b_evals = [evaluate_prediction(p, post, dur_ms, ms) for (p, _, dur_ms), post, ms in zip(clips, beam_post, beam_ms)]
        b_sum = summarize_results(f"{label} [Beam-4 + 651-Trie + ITN/Post]", b_evals)

        for tag, s in [("Greedy + neues ITN/Post", g_sum), ("Beam-4 + 679-Trie + neues ITN/Post", b_sum)]:
            rtf_val = s["avg_long_rtf"] if s["avg_long_rtf"] is not None else 0.0
            row = f"| **{label}** ({tag}) | {s['overall_wer_pct']:.1f} % | {s['overall_cer_pct']:.1f} % | {s['med_term_recall_pct']:.1f} % | {s['dosage_accuracy_pct']:.1f} % | {rtf_val:.3f} |"
            report_lines.append(row)
            print(" ", row)

        details.append((label, clips, greedy_raw, greedy_post, beam_raw, beam_post))

    report_lines.append("\n## Beispiel-Verbesserungen (Greedy vs. Beam-4 + 651-Arzneistoff-Trie + ITN)\n")
    for label, clips_d, g_raw, g_post, b_raw, b_post in details:
        report_lines.append(f"### {label}\n")
        for (p, _, _), gr, gp, br, bp in zip(clips_d, g_raw, g_post, b_raw, b_post):
            if p["category"] == "silence":
                continue
            if gp != bp:
                report_lines.append(f"- **`{p['id']}`** (Ref: _{p['text']}_)")
                report_lines.append(f"  - Greedy+ITN: `{gp}`")
                report_lines.append(f"  - **Beam-4+Trie+ITN:** `{bp}`")

    out_path = ROOT / "eval" / "sota_upgrade_benchmark_report.md"
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nReport gespeichert: {out_path}")


if __name__ == "__main__":
    main()
