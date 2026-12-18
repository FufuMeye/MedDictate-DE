# MedDictate DE – 3-Säulen-Benchmark (Objektive Gesamt-Auswertung)

Misst alle 3 lokalen INT8-Modelle gleichzeitig auf:
1. **Säule 1 – Echte menschliche Stimmen (`google/fleurs de_de` Test, 40 Sprecher):** Prüft *Catastrophic Forgetting* / Overfitting auf synthetisches TTS.
2. **Säule 2 – Saubere ungesehene Medizin-Sprache (`GermSyntMedASR` Test, 40 Sätze):** Prüft reinen medizinischen Fachbegriffs-Fortschritt (Roh vs. inkl. Browser-LASA-Post-Processor).
3. **Säule 3 – Deine 14 echten Aufnahmen (`eval/recordings/`):** End-to-End inkl. Zahlwort-Normalisierung & LASA-Wirkstoff-Korrektur.

| Modell (INT8 ONNX) | Größe | Säule 1: FLEURS Echt (WER / CER) | Säule 2: Medizin-Test (Roh → +LASA) | Säule 3: Deine 14 Clips (WER / Med-Recall / Dosis) | Kurz-Latenz |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FastConformer 115M (Baseline)** | 136 MB | **11.0 %** / 8.8 % | **25.6 %** → **24.9 %** (CER 5.2 %) | **57.5 %** / **33.3 %** / **60.9 %** | 109.9 ms |
| **Med-FastConformer 115M (Finetuned)** | 136 MB | **10.9 %** / 7.5 % | **21.1 %** → **20.5 %** (CER 5.5 %) | **60.8 %** / **28.1 %** / **17.4 %** | 112.6 ms |
| **Mediform Parakeet Medical DE INT8** | 933 MB | **5.2 %** / 1.4 % | **13.5 %** → **13.1 %** (CER 3.9 %) | **35.4 %** / **54.4 %** / **78.3 %** | 236.7 ms |