# MedDictate DE – Medizinisches Browser-STT & Lokaler Arztbrief-Assistent

**100 % lokal im Browser auf Klinikrechner-CPUs & WebGPU (DSGVO / § 203 StGB · 0 €/Monat Hosting)**

- **Live-Demo (Cloudflare Pages):** https://meddictate-de.pages.dev
- **Lizenz:** `CC-BY-NC-4.0` (ausschließlich nicht-kommerziell; kommerzielle Lizenzen auf Anfrage)

## Funktionen

1. **Diktat-Studio (Browser-STT):**
   - Lokale FastConformer-TDT/RNNT-Spracherkennung via `onnxruntime-web` (WASM SIMD, Multi-Threading) ohne 30-Sekunden-Padding.
   - Sprachbefehle (*Neue Zeile, Neuer Absatz, Aufzählung, Lösch das, Letzten Satz löschen, Zeile löschen, Alles löschen*) + klinisches ITN (`RR 135/85 mmHg`, `1-0-1`, `mg/dl`, `µg`), medizinische Abkürzungen (`NSTEMI`, `STEMI`, `COPD`, …), OOV-geschützte BfArM-Orthografie (4.833 ICD-10/OPS-Begriffe) und harte AMK/ISMP-LASA-Sperre.
   - Rohtext-Transparenz und akustische Wort-Konfidenz-Prüfleiste.
2. **Arztbrief-Assistent & Mini-Befundomat:**
   - Frei anpassbare Klinik-Schablonen (`[Platzhalter]` / `{{Platzhalter}}`, 100 % Erhalt fester Textblöcke, lokal im Browser gespeichert).
   - Deterministischer **Mini-Befundomat** (Innere Medizin, Neurostatus inkl. GCS 3–15, Chirurgie/Wundstatus, Vitalparameter) mit 1-Klick-Normalbefund und widerspruchsfreien Pathologie-Chips.
   - **Section-by-Section Lokal-SLM** (`@huggingface/transformers` v4, frischer KV-Cache je Abschnitt) mit dem feingetunten **`Med-Arztbrief LFM2.5 1.2B DE`** (799 MB WebGPU / 885 MB CPU) sowie deterministischem **Fakten-Wächter** (< 2 ms: Zahlen, Negationen, IMPP-651-Wirkstoffe, `rechts ↔ links`-Seitenprüfung, Organ-Halluzinationsschutz inkl. 1-Pass-Reparatur & Original-Fallback).
3. **Methodik & Modelle-Hub:**
   - Transparente Benchmarks (`MedASR-Bench-DE` & Phase 3 v2 Arztbrief-Evaluation), Light & Dark Mode, KIS-Copy, `.txt`/`.md`/Druck-Export.

## Veröffentlichte Modelle & Datensätze (Hugging Face, `CC-BY-NC-4.0`)

| Ressource | Typ | Größe | Kernmetriken | Link |
|---|---|---:|---|---|
| **Med-Parakeet 627M DE** | STT ONNX INT8 | 707 MB | MultiMed WER **7,5 %** · Med-Recall **94,4 %** · Negation **100 %** · 0 LASA | [YayaMe13/med-parakeet-627m-de-onnx](https://huggingface.co/YayaMe13/med-parakeet-627m-de-onnx) |
| **Med-FastConformer 115M DE** | STT ONNX INT8 | 149 MB | MultiMed WER **14,5 %** · ab 4 GB RAM · ~30–60x Echtzeit | [YayaMe13/med-fastconformer-115m-de-onnx](https://huggingface.co/YayaMe13/med-fastconformer-115m-de-onnx) |
| **Med-Arztbrief LFM2.5 1.2B DE** | Arztbrief SLM ONNX Q4/Q4F16 | 799 / 885 MB | Stress Halluz. **0,0 %** · Zahlen **95,5 %** · Gold Stil-F1 **49,4 %** · 0 Organ-/Seitenfehler | [YayaMe13/med-arztbrief-lfm25-1.2b-de-onnx](https://huggingface.co/YayaMe13/med-arztbrief-lfm25-1.2b-de-onnx) |
| **Arzneistoffe-DE-651** | Audio-Datensatz (FLAC) | 337 MB | 651 IMPP-M2-Wirkstoffe · 2.169 Clips (5,33 h) · 30 DE-Stimmen | [YayaMe13/arzneistoffe-de-651-audio](https://huggingface.co/datasets/YayaMe13/arzneistoffe-de-651-audio) |

## Schnellstart (Lokal)

```powershell
cd web
npm install
npm run dev
```

Öffne `http://localhost:5173`.

### Tests & Cloudflare-Build

```powershell
cd web
npm test
npm run typecheck
npm run build:cloudflare
```

## Datenschutz & Klinischer Hinweis

- Audio, Diktate, Schablonen und Arztbrief-Entwürfe bleiben vollständig im Browser des Endgeräts (kein Backend-Server, keine Telemetrie).
- **Kein Medizinprodukt (EU-MDR):** Alle transkribierten und generierten Texte sind Dokumentations-Entwürfe und müssen vor Übernahme in das KIS ärztlich geprüft und freigegeben werden.
