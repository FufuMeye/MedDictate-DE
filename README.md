# MedDictate DE – Leichtgewichtiges deutsches medizinisches Browser-STT

**100 % lokal im Browser auf Klinikrechner-CPUs (DSGVO / § 203 StGB)** – entwickelt nach dem **Evidence-First-Prinzip**: Erst alle Architektur-Kandidaten auf **echter ärztlicher Sprache** im Browser vermessen (WER, Med-Term-Recall, 3s- vs. 15s-Latenz, Peak-RAM), dann gezielt nur den Gewinner optimieren oder direkt produktiv schalten.

## Projektstruktur

- `web/` – React + TypeScript + Vite Browser-App:
  - **Diktat-Studio:** Echtzeit-Diktat (Mikrofon / Push-to-Talk / Datei-Upload), Rohtext- & formatierte Ansicht, Diktierbefehle (*Punkt, Komma, Neuer Absatz, Überschrift Befund …*), klinische Formatierung (`RR 130/80 mmHg`, `1-0-1`, `mg/µg/ml`), erweiterbares Klinik-Lexikon, KIS-Copy/Export.
  - **Real-Audio-Recorder (Phase 0):** Geführter Aufnahme-Assistent für 35 kuratierte deutsche Arztbrief-/Befund-Prompts (Kurz 3–5 s, Lang 10–20 s, Stille) inkl. ZIP/JSON+WAV-Export.
  - **Benchmark-Labor (Phase 1/2):** Misst alle 4 STT-Engines gegen dieselben echten Aufnahmen (WER, CER, Med-Term-Recall, Dosierungs-Score, Latenz 3 s vs. 15 s, RTF, RAM, Halluzinationsrate) und exportiert den Gate-Report.
- `eval/` – 35 kuratierte klinische Referenz-Prompts (`real_eval_prompts_de.json`) & Diktierbefehl-Edge-Cases (`dictation_command_cases.json`).
- `ml/` & `notebooks/` – Google-Colab-Pro-Tools:
  - `notebooks/00_export_existing_models_onnx.ipynb` (**Phase 1, ~10 Min.**): Exportiert `primeline/whisper-tiny-german-1224`, `nvidia/stt_de_fastconformer_hybrid_large_pc` und `Mediform/parakeet-medical-de` nach INT8 ONNX inkl. CPU-Smoke-Test – ohne vorheriges Training!
  - `notebooks/01_data_and_synthetic_pipeline.ipynb` & `02_finetune_winner_colab.ipynb` (**Phase 3, nur falls Gate = Pfad B**): Gezieltes Finetuning des gemessenen Gewinners mit öffentlichen Medizin-Daten, allgemeindeutschem Anker & lokaler Piper-TTS-Lückenfüllung.
- `deploy/` – 100-%-Offline Klinik-Intranet-Deployment (`nginx.conf`, `Dockerfile`) mit `COOP/COEP`-Headern für Multi-Thread WASM und strikter CSP (`connect-src 'self'`).

## Schnellstart (Lokal)

```powershell
cd "c:\My Web Sites\Speech to Text\web"
npm install
npm run dev
```

Öffne `http://localhost:5173` (ideal auch in **Microsoft Edge**, um zusätzlich den lokalen `Edge On-Device Speech API`-Kandidaten zu testen).

### Tests & Build

```powershell
# Web-App Tests & Build
cd "c:\My Web Sites\Speech to Text\web"
npm test
npm run typecheck
npm run build

# Python-ML-Tests
cd "c:\My Web Sites\Speech to Text\ml"
python -m pytest tests/
```

## Datenschutz & Medizinprodukt-Hinweis

- Im Offline-/Intranet-Modus (`offline-local`) lädt die App alle `.onnx`- und `.wasm`-Dateien ausschließlich von `/models/` und `/wasm/` (`env.allowRemoteModels = false`).
- Der Edge-Speech-Adapter erzwingt hart `recognition.processLocally = true` und verweigert den Start, falls kein lokales `de-DE`-Modell verfügbar ist (kein stiller Cloud-Fallback).
- **Klinischer Hinweis:** MedDictate DE ist ein Dokumentations-Hilfsmittel und ersetzt keine ärztliche Freigabe (insbesondere bei Dosierungen, Zahlen und Seitenangaben).
