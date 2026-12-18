# Pre-Processing vs. Post-Processing Ablation (139 reale Aufnahmen)

Säulen: `MultiMed-DE` (60 Clips), `FLEURS-DE` (37 Clips), `MedASR-Bench-DE Gold-Set (42/60 Clips)`.

| Modell | Stufe | MultiMed WER | MultiMed Med-Rec | MultiMed Neg | FLEURS WER | Gold WER | Gold CER | Gold Dosis | Gold Neg | LASA | Stille |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Med-Parakeet 627M DE (707 MB) | 1. Roh (kein Pre, kein Post) | 7.1 % | 93.5 % | 100.0 % | 6.5 % | 27.1 % | 11.6 % | 84.8 % | 96.6 % | 0 | 0.0 % |
| Med-Parakeet 627M DE (707 MB) | 2. Nur Audio-Preprocessing (80 Hz HPF + Peak-Norm.) | 7.2 % | 93.5 % | 100.0 % | 6.3 % | 26.5 % | 11.1 % | 84.8 % | 96.6 % | 0 | 0.0 % |
| Med-Parakeet 627M DE (707 MB) | 3. Nur Post-Processing (ITN + OOV/BfArM + LASA) | 7.4 % | 93.5 % | 100.0 % | 6.6 % | 19.8 % | 7.8 % | 92.4 % | 96.6 % | 0 | 0.0 % |
| Med-Parakeet 627M DE (707 MB) | 4. Vollständig (Pre- + Post-Processing) | 7.5 % | 94.4 % | 100.0 % | 6.4 % | 19.4 % | 8.0 % | 90.9 % | 96.6 % | 0 | 0.0 % |
| Med-FastConformer 115M DE (149 MB) | 1. Roh (kein Pre, kein Post) | 14.3 % | 82.2 % | 89.3 % | 11.8 % | 85.6 % | 68.8 % | 0.0 % | 100.0 % | 0 | 0.0 % |
| Med-FastConformer 115M DE (149 MB) | 2. Nur Audio-Preprocessing (80 Hz HPF + Peak-Norm.) | 14.5 % | 82.2 % | 89.3 % | 11.5 % | 85.2 % | 69.7 % | 0.0 % | 100.0 % | 0 | 0.0 % |
| Med-FastConformer 115M DE (149 MB) | 3. Nur Post-Processing (ITN + OOV/BfArM + LASA) | 14.2 % | 82.2 % | 89.3 % | 10.5 % | 64.9 % | 44.8 % | 33.3 % | 100.0 % | 0 | 0.0 % |
| Med-FastConformer 115M DE (149 MB) | 4. Vollständig (Pre- + Post-Processing) | 14.5 % | 82.2 % | 89.3 % | 10.4 % | 65.4 % | 46.7 % | 31.8 % | 100.0 % | 0 | 0.0 % |
