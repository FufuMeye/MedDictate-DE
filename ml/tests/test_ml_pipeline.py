"""Automated local tests for the Python ML utilities, clinical metrics, synthetic
split leakage protection, and Colab notebook JSON/Python syntax integrity."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from evaluate_real_audio import compute_wer, evaluate_prediction, summarize_results
from german_num_to_words import (
    FASTCONFORMER_ALLOWED_CHARS,
    int_to_german_words,
    normalize_for_fastconformer_115m,
)
from prepare_arztbrief_slot_dataset import audit_slot_pair, parse_letter_sections
from run_medasr_bench_de import score_lasa_swaps, score_negation_preservation
from synthetic_generator import build_leakage_free_text_splits
from text_normalizer import normalize_german_clinical_text


def test_medasr_bench_de_gold_set_and_safety_scorers() -> None:
    gold = json.loads((ROOT / "eval" / "medasr_bench_de_prompts.json").read_text(encoding="utf-8"))
    prompts = gold["prompts"]
    assert len(prompts) == 60
    ids = [p["id"] for p in prompts]
    assert len(set(ids)) == 60

    cats: dict[str, int] = {}
    for p in prompts:
        cat = p["benchCategory"]
        cats[cat] = cats.get(cat, 0) + 1
    assert cats == {
        "lasa_drugs": 10,
        "dosages": 10,
        "vitals_labs": 10,
        "negations": 10,
        "long_reports": 10,
        "silence_noise": 10,
    }

    # Negation preservation catches dropped "kein"
    h_bad, t_bad, missed = score_negation_preservation(
        "Kein Perikarderguss, keine intrakardialen Thromben.",
        "Perikarderguss, intrakardiale Thromben.",
        ["kein Perikarderguss", "keine intrakardialen Thromben"],
    )
    assert h_bad == 0 and t_bad == 2 and len(missed) == 2

    h_ok, t_ok, _ = score_negation_preservation(
        "Kein Perikarderguss, keine intrakardialen Thromben.",
        "Kein Perikarderguss und keine Thromben.",
        ["kein Perikarderguss", "keine intrakardialen Thromben"],
    )
    assert h_ok == 2 and t_ok == 2

    # LASA swap catches dangerous Cefotaxim -> Cefuroxim substitution
    _, swaps = score_lasa_swaps(
        "Umstellung auf Cefotaxim intravenös.",
        "Umstellung auf Cefuroxim intravenös.",
        ["Cefuroxim", "Ceftriaxon"],
    )
    assert swaps == ["Cefuroxim"]


def test_german_num_to_words_eliminates_all_digits_and_oov() -> None:
    assert int_to_german_words(0) == "null"
    assert int_to_german_words(47) == "siebenundvierzig"
    assert int_to_german_words(135) == "einhundertfünfunddreißig"
    assert int_to_german_words(1000) == "eintausend"

    sample = "Metoprolol 47,5 mg 1-0-1, RR 135/85 mmHg, SpO2 98 %, 36,8 °C, 68-jährige Patientin."
    out = normalize_for_fastconformer_115m(sample)
    assert not any(ch.isdigit() for ch in out), f"Digits left in: {out}"
    assert set(out).issubset(FASTCONFORMER_ALLOWED_CHARS)
    assert "siebenundvierzig Komma fünf Milligramm eins null eins" in out
    assert "einhundertfünfunddreißig zu fünfundachtzig Millimeter Quecksilbersäule" in out
    assert "achtundsechzig jährige" in out


def test_text_normalizer_preserves_german_case_and_umlauts() -> None:
    raw = "  Röntgenthorax  ohne  Pleuraerguss , L-Thyroxin 75 mcg  1-0-0  . "
    out = normalize_german_clinical_text(raw)
    assert out == "Röntgenthorax ohne Pleuraerguss, L-Thyroxin 75 µg 1-0-0."


def test_clinical_evaluation_and_gate_verdict() -> None:
    prompt_speech = {
        "id": "short-03",
        "category": "short",
        "text": "Metoprolol 47,5 mg 1-0-1 sowie Ramipril 5 mg 1-0-0.",
        "medTerms": ["Metoprolol", "Ramipril"],
        "dosages": ["47,5 mg", "1-0-1", "5 mg", "1-0-0"],
    }
    prompt_silence = {
        "id": "silence-01",
        "category": "silence",
        "text": "",
        "medTerms": [],
        "dosages": [],
    }

    assert compute_wer(prompt_speech["text"], prompt_speech["text"]) == 0.0
    c1 = evaluate_prediction(prompt_speech, prompt_speech["text"], 4000.0, 800.0)
    c2 = evaluate_prediction(prompt_silence, "", 4000.0, 1.0)
    summary = summarize_results("test-model", [c1, c2])
    assert summary["gate_verdict"] == "PATH_A_READY"
    assert summary["med_term_recall_pct"] == 100.0
    assert summary["silence_hallucination_rate_pct"] == 0.0

    # Missed drug term flips gate to PATH_B_FINETUNE
    c_bad = evaluate_prediction(
        prompt_speech,
        "Metroprolol 47,5 mg 1-0-1 sowie Ramil 5 mg 1-0-0.",
        4000.0,
        800.0,
    )
    summary_bad = summarize_results("test-model-weak", [c_bad])
    assert summary_bad["gate_verdict"] == "PATH_B_FINETUNE"
    assert dict(summary_bad["top_missed_med_terms"]).get("Metoprolol") == 1


def test_synthetic_splits_are_leakage_free_and_respect_missed_terms() -> None:
    seed_json = ROOT / "ml" / "lexicon" / "clinical_seed_de.json"
    train, val = build_leakage_free_text_splits(
        seed_json=seed_json,
        missed_terms=["SonderfachbegriffXYZ"],
        num_train=60,
        num_val=20,
        seed=7,
    )
    assert len(train) > 0 and len(val) > 0
    train_texts = {s.text for s in train}
    val_texts = {s.text for s in val}
    assert train_texts.isdisjoint(val_texts)
    assert any("SonderfachbegriffXYZ" in s.text for s in train)


def test_colab_notebooks_valid_json_and_python_syntax() -> None:
    nb_dir = ROOT / "notebooks"
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    assert len(notebooks) == 7

    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "cells" in nb and len(nb["cells"]) >= 3
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src_lines = [
                line for line in cell["source"] if not line.lstrip().startswith(("!", "%"))
            ]
            code = "".join(src_lines)
            # Ensure every non-magic Python cell parses cleanly with zero syntax errors
            ast.parse(code, filename=f"{nb_path.name}#cell{idx}")


def test_arztbrief_slot_parser_and_fact_guard() -> None:
    sample = (
        "=== DIAGNOSEN === NSTEMI bei bekannter koronarer Zweigefäßerkrankung === ANAMNESE === Aufnahme bei seit 2 Tagen "
        "bestehendem Thoraxschmerz, kein Fieber. === PROCEDERE === Hausärztliche Kontrolle der Laborwerte in 7 Tagen empfohlen."
    )
    sections = parse_letter_sections(sample)
    assert "Anamnese" in sections and "kein Fieber" in sections["Anamnese"]
    assert "Procedere" in sections and "7 Tagen" in sections["Procedere"]

    audit_ok = audit_slot_pair("Metoprolol 47,5 mg, kein Fieber.", "Metoprolol 47,5 mg 1-0-1? Nein: Metoprolol 47,5 mg, kein Fieber.")
    assert audit_ok["unsupported_drugs"] == []
    audit_bad = audit_slot_pair("Cefotaxim 2 g, kein Fieber.", "Cefuroxim 500 mg, Fieber.")
    assert "Cefuroxim" in audit_bad["unsupported_drugs"]
    assert "500 mg" in audit_bad["unsupported_numbers"]
    assert "kein" in audit_bad["dropped_negations"]
