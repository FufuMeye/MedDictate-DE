# MedDictate DE – Phase-2 Vorab-Benchmark (30 ungesehene deutsche Medizin-Clips + 5 Stille-Clips)

- **Testset:** `LukasGraf123/GermSyntMedASR` (`test`-Split, für alle 3 Modelle ungesehen; Hinweis: synthetische Medizin-Sprache – finale Bestätigung mit 5–10 eigenen echten Sätzen im Recorder empfohlen)
- **Hardware:** Lokale CPU (`onnxruntime` `CPUExecutionProvider`, 4 Threads, identische INT8-ONNX-Dateien aus `web/public/models/`)

## Vergleichs-Matrix

| Engine (INT8 ONNX) | Ladezeit | WER (Ø) | CER (Ø) | Kurz (<6s) | Lang (≥6s) | Stille-Halluz. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FastConformer 115M INT8** | 1644 ms | **26.5 %** | 6.2 % | 136 ms (RTF 0.027) | 187 ms (RTF 0.026) | 0.0 % |
| **Mediform Parakeet Medical DE INT8** | 2391 ms | **21.8 %** | 5.6 % | 290 ms (RTF 0.057) | 381 ms (RTF 0.053) | 0.0 % |
| **primeLine Whisper-Tiny DE INT8** | 484 ms | **51.7 %** | 19.7 % | 197 ms (RTF 0.039) | 204 ms (RTF 0.029) | 0.0 % |

## Beispiel-Transkripte im Direktvergleich (erste 8 medizinische Sätze)

### Satz 1 (`med-01`, 8.6 s)
- **Referenz:** Die Therapie wurde bei unzureichendem Ansprechen auf Haloperidol initiiert.
- **FastConformer 115M INT8** (WER 33.3 %, 241 ms): `Therapie wurde bei unzureichendem Ansprechen auf Halloperidol initidiert.`
- **Mediform Parakeet Medical DE INT8** (WER 88.9 %, 427 ms): `Therapie wurde bei uns reichend im Ansprechen of Holope Ridol initiginum.`
- **primeLine Whisper-Tiny DE INT8** (WER 100.0 %, 215 ms): `für die gute Idee zu sprechen.`

### Satz 2 (`med-02`, 6.3 s)
- **Referenz:** Salmeterol ist ein partialagonist an den Beta-Adrenozeptoren.
- **FastConformer 115M INT8** (WER 57.1 %, 200 ms): `Musal Methalol ist ein Parthalagonist an den Betahartrenozeptoren.`
- **Mediform Parakeet Medical DE INT8** (WER 28.6 %, 323 ms): `Salmetol ist ein Partialagonist an den Betaadrenozeptoren.`
- **primeLine Whisper-Tiny DE INT8** (WER 57.1 %, 219 ms): `Selm Metall ist ein Patialagonist an den Literatrenuzeptoren.`

### Satz 3 (`med-03`, 5.6 s)
- **Referenz:** Postrenal ist eine Obstruktion durch ein Konkrement ausgeschlossen.
- **FastConformer 115M INT8** (WER 12.5 %, 147 ms): `Postronal ist eine Obstruktion durch ein Konkrement ausgeschlossen.`
- **Mediform Parakeet Medical DE INT8** (WER 12.5 %, 287 ms): `Postonal ist eine Obstruktion durch ein Konkrement ausgeschlossen.`
- **primeLine Whisper-Tiny DE INT8** (WER 37.5 %, 210 ms): `Postional ist eine Obstraktion durch ein Konkribbelt ausgeschlossen.`

### Satz 4 (`med-04`, 5.5 s)
- **Referenz:** Intraoperativ wurde der Blutdruck hämodynamisch stabil gehalten.
- **FastConformer 115M INT8** (WER 14.3 %, 153 ms): `Properativ wurde der Blutdruck hämodynamisch stabil gehalten.`
- **Mediform Parakeet Medical DE INT8** (WER 14.3 %, 275 ms): `Prooperativ wurde der Blutdruck hämodynamisch stabil gehalten.`
- **primeLine Whisper-Tiny DE INT8** (WER 57.1 %, 198 ms): `Und operativ wurde der Bluttruckchemodynamisch stabil gehalten.`

### Satz 5 (`med-05`, 5.2 s)
- **Referenz:** Die Gabe von L-Dopa führte zu einer raschen klinischen Besserung.
- **FastConformer 115M INT8** (WER 10.0 %, 150 ms): `Die Gabe von Elopa führte zu einer raschen klinischen Besserung.`
- **Mediform Parakeet Medical DE INT8** (WER 10.0 %, 264 ms): `Die Gabe von Lopah führte zu einer raschen klinischen Besserung.`
- **primeLine Whisper-Tiny DE INT8** (WER 20.0 %, 182 ms): `Die Gabe von Europa führte zu einer raschen klinischen bessere`

### Satz 6 (`med-06`, 7.3 s)
- **Referenz:** Die inspiratorische Kapazität hat sich subjektiv verbessert.
- **FastConformer 115M INT8** (WER 0.0 %, 221 ms): `Die inspiratorische Kapazität hat sich subjektiv verbessert.`
- **Mediform Parakeet Medical DE INT8** (WER 0.0 %, 370 ms): `Die inspiratorische Kapazität hat sich subjektiv verbessert.`
- **primeLine Whisper-Tiny DE INT8** (WER 0.0 %, 190 ms): `Die inspiratorische Kapazität hat sich subjektiv verbessert.`

### Satz 7 (`med-07`, 3.9 s)
- **Referenz:** Es besteht eine Resistenz gegen Cephalosporine.
- **FastConformer 115M INT8** (WER 16.7 %, 125 ms): `Es besteht eine Resistenz gegen Kephallosspurine.`
- **Mediform Parakeet Medical DE INT8** (WER 16.7 %, 229 ms): `Es besteht eine Resistenz gegen Kefalosporine.`
- **primeLine Whisper-Tiny DE INT8** (WER 66.7 %, 188 ms): `Letzt bestät eine Resistenz gegen Gefahr losporgin.`

### Satz 8 (`med-08`, 6.3 s)
- **Referenz:** Die Medikation sollte circa 30 Minuten vor der ersten Mahlzeit erfolgen.
- **FastConformer 115M INT8** (WER 9.1 %, 164 ms): `Die Medikation sollte circa dreißig Minuten vor der ersten Mahlzeit erfolgen.`
- **Mediform Parakeet Medical DE INT8** (WER 9.1 %, 325 ms): `Die Medikation sollte ca. 30 Minuten vor der ersten Mahlzeit erfolgen.`
- **primeLine Whisper-Tiny DE INT8** (WER 9.1 %, 205 ms): `Die Medikation sollte Kirca 30 Minuten vor der ersten Mahlzeit erfolgen.`
