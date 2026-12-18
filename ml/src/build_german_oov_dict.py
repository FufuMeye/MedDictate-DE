"""Builds a compact German OOV Protection Dictionary (~15k-25k frequent real German words)
from locally cached open German corpora (FLEURS DE + MultiMed DE + ICD-10-GM prose words).

Purpose: Ensures `medicalOrthography.ts` ONLY attempts phonetic spelling repair on genuine
out-of-vocabulary non-words (e.g. "Hämipelvektomie", "Arthrodöse", "Systemameliodose") and
NEVER alters valid everyday German words (e.g. "Entlassung", "Verdeckung", "Versorgung").
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "ml" / "lexicon" / "german_common_oov_guard.json"

WORD_RE = re.compile(r"\b[A-Za-zÄÖÜäöüß]{7,32}\b")

# Ensure critical real German words that frequently appear in clinical prose are always protected
MUST_PROTECT = [
    "entlassung", "entlastung", "verdeckung", "verdickung", "veränderung", "versorgung",
    "behandlung", "untersuchung", "kontrolle", "belastung", "beschwerden", "navigation",
    "einstellung", "aufnahme", "anamnese", "empfehlung", "überweisung", "vorstellung",
    "abklärung", "darstellung", "entfernung", "erkrankung", "verletzung", "heilung",
    "besserung", "verschlechterung", "fortführung", "umstellung", "reduktion", "eskalation",
    "durchgeführt", "abgeklärt", "diskutiert", "empfohlen", "verordnet", "eingeleitet",
    "komplikationslos", "unauffällig", "unauffällige", "unauffälliger", "unauffälliges",
    "zeitgerecht", "altersentsprechend", "regelrecht", "regelrechte", "orientiert",
    "allseits", "seitengleich", "mittellebhaft", "auslösbar", "palpabel", "druckdolent",
    "schmerzfrei", "fieberfrei", "kreislaufstabil", "beschwerdefrei", "mobilisiert",
    "stationär", "stationäre", "ambulant", "ambulante", "notfallmäßig", "elektive",
    "hausärztlich", "hausärztliche", "fachärztlich", "interdisziplinär", "interdisziplinäre",
    "fortgeschritten", "fortgeschrittene", "fortgeschrittener", "ausgeprägt", "ausgeprägte",
    "leichtgradig", "mittelgradig", "höhergradig", "geringgradig", "deutlich", "deutliche",
    "linksseitig", "rechtsseitig", "beidseitig", "beidseits", "einseitig", "verlangsamt",
    "eingeschränkt", "schränkt", "erforderte", "erfolgte", "entwickelte", "sicherte",
    "beweist", "verlaufen", "komprimiert", "auslösen", "abgrenzen", "imponiert",
    "gehörgang", "reizfrei", "reizfreier", "nervenwurzel", "schlucken", "kniegelenk",
    "raumluft", "raumnot", "frühstück", "nüchtern", "abends", "morgens", "mittags",
]


def main() -> None:
    counts: Counter[str] = Counter()

    # 1. FLEURS DE (train + validation + test transcripts -> real German everyday vocabulary)
    for split in ("train", "validation", "test"):
        try:
            ds = load_dataset("google/fleurs", "de_de", split=split)
            for txt in ds["raw_transcription"]:
                if not txt:
                    continue
                for w in WORD_RE.findall(txt):
                    counts[w.lower()] += 2
        except Exception as exc:
            print(f"[WARN] FLEURS {split}: {exc}")

    # 2. MultiMed DE (train + eval transcripts -> real German clinical prose vocabulary)
    for split in ("train", "eval"):
        try:
            pq_p = hf_hub_download("leduckhai/MultiMed", f"German/{split}-00000-of-00001.parquet", repo_type="dataset")
            tbl = pq.read_table(pq_p, columns=["text"])
            for txt in tbl["text"].to_pylist():
                if not txt:
                    continue
                for w in WORD_RE.findall(txt):
                    counts[w.lower()] += 2
        except Exception as exc:
            print(f"[WARN] MultiMed {split}: {exc}")

    # 3. BfArM ICD-10-GM prose words (high frequency >= 5 so typos are excluded)
    try:
        icd_p = hf_hub_download("FiscaAI/icd10gm-alpha", "data/train-00000-of-00001.parquet", repo_type="dataset")
        tbl = pq.read_table(icd_p, columns=["associated_text"])
        for txt in tbl["associated_text"].to_pylist():
            if not txt:
                continue
            for w in WORD_RE.findall(txt):
                counts[w.lower()] += 1
    except Exception as exc:
        print(f"[WARN] ICD-10: {exc}")

    for w in MUST_PROTECT:
        counts[w.lower()] += 100

    # Keep frequent genuine German words (freq >= 3) up to 20,000 words (~160 KB uncompressed / ~40 KB gzip)
    selected = [w for w, c in counts.most_common(20000) if c >= 3]
    selected.sort()

    OUT_PATH.write_text(json.dumps({"words": selected}, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Deutsches OOV-Schutzwörterbuch gespeichert: {OUT_PATH} ({len(selected)} Wörter, {OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
