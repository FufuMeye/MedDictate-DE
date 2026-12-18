# MedASR-Bench-DE – Offizieller 3-Säulen- & 7-Metriken-Medizin-Benchmark (Deutsch)

- **Säule 1 (Öffentliche echte deutsche Medizin-Sprache):** `leduckhai/MultiMed` (`German/test`, 60 echte Clips, davon 40 High-Density Medizin)
- **Säule 2 (Allgemeines Deutsch / Anti-Forgetting):** `google/fleurs` (`de_de` TEST, 37 echte Sprecher)
- **Säule 3 (Eigene Arzt-Aufnahmen):** MedASR-Bench-DE Gold-Set (42/60 Clips)
- **Post-Processor:** 100 % echte Browser-Pipeline (`germanItn.ts` + `clinicalFormatting.ts` + `fuzzyDrugMatcher.ts`)

## Säule 1: `leduckhai/MultiMed` (Echte menschliche deutsche Medizin-Sprache, 60 Clips)

| Modell | WER (%) | CER (%) | High-Med WER (%) | Med-Begriff-Recall (%) | Negations-Erhalt (%) | LASA-Swaps | CPU-RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| **NEU: Med-Parakeet 627M DE (Colab, 707 MB, Beam-4 + 679-Trie + ITN)** | 7.5 % | 4.6 % | 7.1 % | 92.5 % | 92.9 % | 0 | 0.063 |
| **NEU: Med-Parakeet 627M DE (Colab, 707 MB, Greedy + ITN)** | 7.2 % | 4.3 % | 7.0 % | 93.5 % | 100.0 % | 0 | 0.048 |
| **ALT: Mediform Parakeet Medical DE (933 MB, Greedy + ITN)** | 44.7 % | 42.5 % | 48.9 % | 52.3 % | 71.4 % | 0 | 0.046 |
| **NEU: Med-FastConformer 115M v2 (Colab, 149 MB, Beam-4 + 679-Trie + ITN)** | 13.6 % | 8.9 % | 12.6 % | 84.1 % | 89.3 % | 0 | 0.033 |
| **NEU: Med-FastConformer 115M v2 (Colab, 149 MB, Greedy + ITN)** | 13.9 % | 9.0 % | 13.3 % | 82.2 % | 89.3 % | 0 | 0.017 |
| **ALT: FastConformer 115M Baseline (136 MB, Beam-4 + 679-Trie + ITN)** | 13.7 % | 9.0 % | 13.0 % | 85.0 % | 92.9 % | 0 | 0.028 |

## Säule 2 (`google/fleurs` de_de) & Säule 3 (Eigene Arzt-Aufnahmen – alle 7 Klinik-Metriken)

| Modell | FLEURS WER | Arzt WER | Arzt CER | Med-Recall | Dosierung | Negations-Erhalt | LASA-Swaps | Stille-Halluz. | CPU-RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NEU: Med-Parakeet 627M DE (Colab, 707 MB, Beam-4 + 679-Trie + ITN)** | 7.1 % | 20.2 % | 9.4 % | 68.0 % | 86.4 % | 96.6 % | 0 | 0.0 % | 0.058 |
| **NEU: Med-Parakeet 627M DE (Colab, 707 MB, Greedy + ITN)** | 6.6 % | 21.9 % | 9.9 % | 66.4 % | 84.8 % | 96.6 % | 0 | 0.0 % | 0.045 |
| **ALT: Mediform Parakeet Medical DE (933 MB, Greedy + ITN)** | 5.7 % | 45.8 % | 26.9 % | 50.0 % | 45.5 % | 89.7 % | 0 | 0.0 % | 0.041 |
| **NEU: Med-FastConformer 115M v2 (Colab, 149 MB, Beam-4 + 679-Trie + ITN)** | 9.8 % | 64.1 % | 45.8 % | 38.5 % | 33.3 % | 100.0 % | 0 | 0.0 % | 0.036 |
| **NEU: Med-FastConformer 115M v2 (Colab, 149 MB, Greedy + ITN)** | 10.5 % | 65.0 % | 44.7 % | 36.1 % | 33.3 % | 100.0 % | 0 | 0.0 % | 0.016 |
| **ALT: FastConformer 115M Baseline (136 MB, Beam-4 + 679-Trie + ITN)** | 11.0 % | 63.0 % | 41.0 % | 38.5 % | 39.4 % | 100.0 % | 0 | 0.0 % | 0.034 |
