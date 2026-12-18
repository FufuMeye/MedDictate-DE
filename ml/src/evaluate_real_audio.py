"""Clinical ASR evaluation & Phase-2 Decision Gate evaluator (mirrors web/src/benchmark/metrics.ts).

Evaluates real physician audio recordings against `eval/real_eval_prompts_de.json` and computes:
- Standard WER & CER
- Medical-Term Recall
- Dosage / Numeric Accuracy
- Silence Hallucination Rate
- Separate Short (3-5s) vs Long (12-20s) RTF
- Automated Phase-2 Gate Verdict (PATH_A_READY vs PATH_B_FINETUNE)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from text_normalizer import normalize_for_wer


@dataclass
class ClipResult:
    prompt_id: str
    category: str
    reference: str
    hypothesis: str
    audio_duration_ms: float
    inference_ms: float
    rtf: float
    wer: float
    cer: float
    med_terms_total: int
    med_terms_hit: int
    missed_med_terms: list[str]
    dosages_total: int
    dosages_hit: int
    missed_dosages: list[str]
    hallucinated_on_silence: bool


def _levenshtein(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = normalize_for_wer(reference).split()
    hyp_words = normalize_for_wer(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> float:
    ref_chars = list(normalize_for_wer(reference).replace(" ", ""))
    hyp_chars = list(normalize_for_wer(hypothesis).replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return _levenshtein(ref_chars, hyp_chars) / len(ref_chars)


def _norm_lookup(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s*-\s*", "-", s)
    return s


def evaluate_prediction(
    prompt: dict,
    hypothesis: str,
    audio_duration_ms: float,
    inference_ms: float,
) -> ClipResult:
    category = prompt["category"]
    rtf = round(inference_ms / audio_duration_ms, 3) if audio_duration_ms > 0 else 0.0

    if category == "silence":
        cleaned = normalize_for_wer(hypothesis)
        hallucinated = len(cleaned) > 0
        return ClipResult(
            prompt_id=prompt["id"],
            category="silence",
            reference="",
            hypothesis=hypothesis,
            audio_duration_ms=audio_duration_ms,
            inference_ms=inference_ms,
            rtf=rtf,
            wer=1.0 if hallucinated else 0.0,
            cer=1.0 if hallucinated else 0.0,
            med_terms_total=0,
            med_terms_hit=0,
            missed_med_terms=[],
            dosages_total=0,
            dosages_hit=0,
            missed_dosages=[],
            hallucinated_on_silence=hallucinated,
        )

    ref_text = prompt["text"]
    wer = round(compute_wer(ref_text, hypothesis), 4)
    cer = round(compute_cer(ref_text, hypothesis), 4)

    norm_hyp = _norm_lookup(hypothesis)
    compact_hyp = norm_hyp.replace(" ", "").replace(".", ",")

    missed_terms: list[str] = []
    hit_terms = 0
    for term in prompt.get("medTerms", []):
        if _norm_lookup(term) in norm_hyp:
            hit_terms += 1
        else:
            missed_terms.append(term)

    missed_dosages: list[str] = []
    hit_dosages = 0
    for dose in prompt.get("dosages", []):
        needle = _norm_lookup(dose)
        compact_needle = needle.replace(" ", "").replace(".", ",")
        if needle in norm_hyp or compact_needle in compact_hyp:
            hit_dosages += 1
        else:
            missed_dosages.append(dose)

    return ClipResult(
        prompt_id=prompt["id"],
        category=category,
        reference=ref_text,
        hypothesis=hypothesis,
        audio_duration_ms=audio_duration_ms,
        inference_ms=inference_ms,
        rtf=rtf,
        wer=wer,
        cer=cer,
        med_terms_total=len(prompt.get("medTerms", [])),
        med_terms_hit=hit_terms,
        missed_med_terms=missed_terms,
        dosages_total=len(prompt.get("dosages", [])),
        dosages_hit=hit_dosages,
        missed_dosages=missed_dosages,
        hallucinated_on_silence=False,
    )


def summarize_results(model_name: str, results: Iterable[ClipResult]) -> dict:
    clips = list(results)
    speech = [c for c in clips if c.category != "silence"]
    short = [c for c in clips if c.category == "short"]
    long_clips = [c for c in clips if c.category == "long"]
    silence = [c for c in clips if c.category == "silence"]

    total_ref_words = 0
    total_word_errs = 0
    total_ref_chars = 0
    total_char_errs = 0
    med_total = 0
    med_hit = 0
    dose_total = 0
    dose_hit = 0
    missed_counter: Counter[str] = Counter()

    for c in speech:
        rw = normalize_for_wer(c.reference).split()
        hw = normalize_for_wer(c.hypothesis).split()
        total_ref_words += len(rw)
        total_word_errs += _levenshtein(rw, hw)

        rc = list(normalize_for_wer(c.reference).replace(" ", ""))
        hc = list(normalize_for_wer(c.hypothesis).replace(" ", ""))
        total_ref_chars += len(rc)
        total_char_errs += _levenshtein(rc, hc)

        med_total += c.med_terms_total
        med_hit += c.med_terms_hit
        dose_total += c.dosages_total
        dose_hit += c.dosages_hit
        missed_counter.update(c.missed_med_terms)

    wer_pct = round((total_word_errs / total_ref_words) * 100, 1) if total_ref_words else 0.0
    cer_pct = round((total_char_errs / total_ref_chars) * 100, 1) if total_ref_chars else 0.0
    med_recall_pct = round((med_hit / med_total) * 100, 1) if med_total else 100.0
    dosage_pct = round((dose_hit / dose_total) * 100, 1) if dose_total else 100.0
    silence_halluc_pct = (
        round((sum(1 for c in silence if c.hallucinated_on_silence) / len(silence)) * 100, 1)
        if silence
        else 0.0
    )

    avg_short_ms = round(sum(c.inference_ms for c in short) / len(short), 1) if short else None
    avg_long_rtf = round(sum(c.rtf for c in long_clips) / len(long_clips), 3) if long_clips else None

    if wer_pct <= 10.0 and med_recall_pct >= 90.0 and dosage_pct >= 95.0 and silence_halluc_pct == 0.0:
        verdict = "PATH_A_READY"
    else:
        verdict = "PATH_B_FINETUNE"

    return {
        "model_name": model_name,
        "clips_evaluated": len(clips),
        "overall_wer_pct": wer_pct,
        "overall_cer_pct": cer_pct,
        "med_term_recall_pct": med_recall_pct,
        "dosage_accuracy_pct": dosage_pct,
        "silence_hallucination_rate_pct": silence_halluc_pct,
        "avg_short_latency_ms": avg_short_ms,
        "avg_long_rtf": avg_long_rtf,
        "gate_verdict": verdict,
        "top_missed_med_terms": missed_counter.most_common(15),
        "clips": [asdict(c) for c in clips],
    }


def run_folder_evaluation(
    prompts_json: Path,
    recordings_dir: Path,
    transcribe_fn: Callable[[Path], tuple[str, float, float]],
    model_name: str,
) -> dict:
    """Runs `transcribe_fn(wav_path) -> (text, audio_ms, inference_ms)` over recorded real clips."""
    data = json.loads(prompts_json.read_text(encoding="utf-8"))
    results: list[ClipResult] = []
    for prompt in data["prompts"]:
        wav_path = recordings_dir / f"{prompt['id']}.wav"
        if not wav_path.exists():
            continue
        hyp, audio_ms, inf_ms = transcribe_fn(wav_path)
        results.append(evaluate_prediction(prompt, hyp, audio_ms, inf_ms))
    return summarize_results(model_name, results)
