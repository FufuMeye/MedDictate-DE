# MedDictate DE – SOTA-Upgrade-Benchmark (Beam-4 + 651-Arzneistoff-Trie + Deutsches ITN)

- **Testdaten:** Deine 14 echten Mikrofon-Aufnahmen (`eval/recordings/`)
- **Post-Processor:** 100 % echte TypeScript-Browser-Pipeline (`germanItn.ts` + `clinicalFormatting.ts` + `fuzzyDrugMatcher.ts`)

| Modell & Decoder-Modus | WER (%) | CER (%) | Med-Begriff-Recall (%) | Dosier-Genauigkeit (%) | Long-RTF (CPU) |
|---|---:|---:|---:|---:|---:|
| **Mediform Parakeet Medical DE (933 MB MatMul-INT8)** (Greedy + neues ITN/Post) | 35.4 % | 13.8 % | 54.4 % | 78.3 % | 0.059 |
| **Mediform Parakeet Medical DE (933 MB MatMul-INT8)** (Beam-4 + 679-Trie + neues ITN/Post) | 34.8 % | 10.8 % | 61.4 % | 73.9 % | 0.072 |
| **FastConformer 115M Baseline (136 MB INT8)** (Greedy + neues ITN/Post) | 58.0 % | 24.8 % | 31.6 % | 56.5 % | 0.022 |
| **FastConformer 115M Baseline (136 MB INT8)** (Beam-4 + 679-Trie + neues ITN/Post) | 56.4 % | 24.1 % | 29.8 % | 60.9 % | 0.033 |

## Beispiel-Verbesserungen (Greedy vs. Beam-4 + 651-Arzneistoff-Trie + ITN)

### Mediform Parakeet Medical DE (933 MB MatMul-INT8)

- **`short-01`** (Ref: _Blutdruck 135 zu 85 mmHg, Herzfrequenz 72 pro Minute._)
  - Greedy+ITN: `RR 135/85 mmHg, Herzfrequenz, fanzierte Schläge pro Minute.`
  - **Beam-4+Trie+ITN:** `RR 135/85 mmHg, Herzfrequenz, 2 Schläge pro Minute.`
- **`short-03`** (Ref: _Metoprolol 47,5 mg 1-0-1 sowie Ramipril 5 mg 1-0-0._)
  - Greedy+ITN: `Metoprolol 47,5 m sowie Ramipril 5 mg eins null`
  - **Beam-4+Trie+ITN:** `Metoprolol 47,5 m 101 sowie Ramipril 5 mg`
- **`short-08`** (Ref: _Hochsensitives Troponin T 18 ng/l, Kreatinin 1,1 mg/dl._)
  - Greedy+ITN: `Hochsensitives Troponin T, 18 Nanog pro L, Kreatinin 1,1 m pro Dezil`
  - **Beam-4+Trie+ITN:** `Hochsensitives Troponin T, 18 Nanog pro L, Kreatinin 1,1 mg/dl`
- **`short-10`** (Ref: _L-Thyroxin 75 µg 1-0-0 bei bekannter Hypothyreose._)
  - Greedy+ITN: `Ltroxin 75 µg 1-0-0 bei bekannter Hypotherose`
  - **Beam-4+Trie+ITN:** `L-Thyroxin 75 µg 1-0-0 bei bekannter Hypotherose`
- **`long-01`** (Ref: _Anamnese: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern Abend bestehender Belastungsdyspnoe und retrosternalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes mellitus Typ 2._)
  - Greedy+ITN: `Anamnese-: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern bestehender Belastungsdysnö- und Rhythostendalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflemen sowie ein Diabetes myitis typ 2`
  - **Beam-4+Trie+ITN:** `Anamnese-:. Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern bestehender Belastungsdysnö- und Rhythostendalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflemen sowie ein Diabetes myitis typ 2`
- **`long-02`** (Ref: _Echokardiografie: Normal großer linker Ventrikel mit leichtgradig reduzierter systolischer Pumpfunktion, Ejektionsfraktion circa 48 Prozent. Geringgradige Mitralklappeninsuffizienz, kein Perikarderguss, keine intrakardialen Thromben._)
  - Greedy+ITN: `Echiokardiographie,:, normalgroßer, linker Ventrikel mit leichgradiger reduzierter systolischer Punktfunktion, Egitionsfraktion ca. 48 Prozentpunkt, geringradige Metralkappeninsuffizienz, kein Perikardiagros, keine intrakardialen Thromben,`
  - **Beam-4+Trie+ITN:** `Echiokardiographie,:, normalgroßer linke Ventrikel mit leichtgradiger reduzierter systolischer Punktfunktion, Egitionsfraktion ca. 48 Prozentpunkt, geringradige Mitralkappeninsuffizienz, kein Perikardiagros, keine intrakardialen Thromben,`
- **`long-03`** (Ref: _Entlassungsmedikation: Apixaban 5 mg 1-0-1, Torasemid 10 mg 1-0-0, Bisoprolol 2,5 mg 1-0-1, Candesartan 16 mg 1-0-0 und Atorvastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte._)
  - Greedy+ITN: `Entlastungsmedikation,:, Apixaban, 5 mg 1-0-1, Torasemid 10 mg 1-0-0, Bisoprolol 2,5 mg, Candesartan 16 mg 1-0-0 und Atorvastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und der Elektrolyte`
  - **Beam-4+Trie+ITN:** `Entlastungsmedikation,:, Apixaban 5 mg 1-0-1, Torasemid 10 mg 1-0-0, Bisoprolol 101 Candesartan 16 mg0 und Atorvastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und der Elektrolyte`
- **`long-04`** (Ref: _Neurologischer Untersuchungsbefund: Patient wach, allseits orientiert, keine Aphasie oder Dysarthrie. Pupillen isokor und prompt lichtreagibel, kein Nystagmus, keine faziale Asymmetrie. Im Armhalteversuch kein Absinken, Muskeleigenreflexe seitengleich mittellebhaft auslösbar._)
  - Greedy+ITN: `Neurologischer Untersuchungsbewund: Patient wach, allseitsorientiert, keine Aphasie oder Dysathrie. Pupinisokon, keinen Stagmus, keine Fahrasymmetrie. Armhalteversuch kein Absegen, Muskelrecht leiden gleich mit der lebhaft auslösbar.`
  - **Beam-4+Trie+ITN:** `Neurologischer Untersuchungsbefund: Patient wach, allseitsorientiert, keine Aphasie oder Dysathrie. Pupillenisokon, Promptlichtreagibel, keine Facialasymmetrie. Armhalteversuch kein Absen, Muskeleigenrecht leiden gleich mit der lebhaft auslösbar`
### FastConformer 115M Baseline (136 MB INT8)

- **`short-01`** (Ref: _Blutdruck 135 zu 85 mmHg, Herzfrequenz 72 pro Minute._)
  - Greedy+ITN: `Blutdruck unter fünfzig zu fünf achtzig Millimeter H HF 20/min.`
  - **Beam-4+Trie+ITN:** `Blutdruck unter fünfzig zu fünf achtzig Millimeter H. HF 20/min.`
- **`short-03`** (Ref: _Metoprolol 47,5 mg 1-0-1 sowie Ramipril 5 mg 1-0-0._)
  - Greedy+ITN: `Metropol wie sieben 40,5 mg 1-0-1, sowie im Ramipril 5 mg eins.`
  - **Beam-4+Trie+ITN:** `Metropol wie sieben, 40,5 mg 1-0-1, sowie im Ramipril 5 mg eins.`
- **`short-04`** (Ref: _Röntgenthorax ohne pneumonische Infiltrate oder Pleuraerguss._)
  - Greedy+ITN: `Röntgentors oder palmonische Infiltrate oder blaue Ergos.`
  - **Beam-4+Trie+ITN:** `Röntgentors oder palmonische Infiltrate oder Blauergus.`
- **`short-07`** (Ref: _Pantoprazol 40 mg 1-0-0 nüchtern vor dem Frühstück._)
  - Greedy+ITN: `Pantoprazol 40 mg eins neun nüchtern vor dem Frühstück.`
  - **Beam-4+Trie+ITN:** `Pantoprazol 40 mg eines Null nüchtern vor dem Frühstück.`
- **`short-08`** (Ref: _Hochsensitives Troponin T 18 ng/l, Kreatinin 1,1 mg/dl._)
  - Greedy+ITN: `Hochsensitive ist Thropolin T 8 Nanogramm polytacreatinin, 1,1 mg pol dezid.`
  - **Beam-4+Trie+ITN:** `Hochsensitive ist Tropon in T 8 Nanogramm polytacreatinin, 1,1 mg pro dezidiert.`
- **`short-10`** (Ref: _L-Thyroxin 75 µg 1-0-0 bei bekannter Hypothyreose._)
  - Greedy+ITN: `L Tiroxin 75 µg I Null Null bei bekannter Hypoteuryose.`
  - **Beam-4+Trie+ITN:** `L Tiroxin 75 µg I Null Null bei bekannter Hypoteriose.`
- **`long-01`** (Ref: _Anamnese: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern Abend bestehender Belastungsdyspnoe und retrosternalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes mellitus Typ 2._)
  - Greedy+ITN: `An am Niethedoppelpunkt der achtundsechzigjährige Patient steht sich notfallmäßig wegen seit gestern bestehender Belastungsdiskul und Rhizoständer Eindruckgefühl vor, an Vorerkrankungen bestehen eine adresle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes minute Typ 2.`
  - **Beam-4+Trie+ITN:** `An am nächsten: der achtundsechzigjährige Patient steht sich notfallmäßig wegen seit gestern bestehender Belastungsdisnöt und rittoständer Eindruckgefühl vor, an Vorerkrankungen bestehen eine adresle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes minute Typ 2.`
- **`long-02`** (Ref: _Echokardiografie: Normal großer linker Ventrikel mit leichtgradig reduzierter systolischer Pumpfunktion, Ejektionsfraktion circa 48 Prozent. Geringgradige Mitralklappeninsuffizienz, kein Perikarderguss, keine intrakardialen Thromben._)
  - Greedy+ITN: `Editokardigarphie: normal großer Linka Windrika mit gleichgradig reduzierter historischer Punktfunktion, Editionsfraktion circa 48 %., geringgradige Migralkappeninsuffizienz, kein perikade Großkomma, keine digital intrakardialen Thronben.`
  - **Beam-4+Trie+ITN:** `Xukardiger: normal großer linker Windrick mit gleichgradig reduzierter historischer Pumpfunktion, Editionsfraktion circa 48 %., geringgradige Migralkappeninsuffizienz, kein perikade Großkomma, keine digitalen Thromben.`
- **`long-03`** (Ref: _Entlassungsmedikation: Apixaban 5 mg 1-0-1, Torasemid 10 mg 1-0-0, Bisoprolol 2,5 mg 1-0-1, Candesartan 16 mg 1-0-0 und Atorvastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte._)
  - Greedy+ITN: `Entlastungsmedikation,: Apicaran, 5 mg, 1-0-1, Thora Semi, 10 mg, eins Null Nullkomma Bize pro Null sind 2,5 mg 1-1-0-1 Candesartan 16 mg eins neun Null und in Atova Statin 40 mg Null Null I bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.`
  - **Beam-4+Trie+ITN:** `Entlassungsmedikation,: Api zerbannen, 5 mg 1-0-1, Thora Semi, 10 mg 1-0-0 komma Bull sind 2,5 mg Iull eins Kanda Satan 16 mg eins neun Null und in Atova Statin 40 mg Null I bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.`
- **`long-04`** (Ref: _Neurologischer Untersuchungsbefund: Patient wach, allseits orientiert, keine Aphasie oder Dysarthrie. Pupillen isokor und prompt lichtreagibel, kein Nystagmus, keine faziale Asymmetrie. Im Armhalteversuch kein Absinken, Muskeleigenreflexe seitengleich mittellebhaft auslösbar._)
  - Greedy+ITN: `Neurologischer Untersuchungsbefund: Patientwach, allseits orientiert, keine Aphasi oder Dysadri, Pupillen Isokor, Promptlichtreagebel, keine Syttakus, keine Fazialasymmetrie, im Armhalteversuch keinen Absinken, Muskeleigenreflex seien gleichmittel lebhaft auslösbar.`
  - **Beam-4+Trie+ITN:** `Neurologischer Untersuchungsbefund: Patientwach, allseits orientiert, keine Aphasi oder Dysadri. Pupien Isomor, Promptlicht Reagibel, keine System, keine Fazialasymmetrie, im Armhalteversuch keinen absinken, Muskeleigenreflex seien gleichmittel lebhaft auslösbar.`