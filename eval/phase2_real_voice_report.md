# MedDictate DE – Phase-2 Gate-Report (Echte Stimme inkl. Post-Processor · 14 Clips)

## Entscheidungs-Matrix (100 % echte Stimme, inkl. Diktierbefehle & Dosierungs-Formatierung)

| Engine (INT8 ONNX, lokal) | Größe | WER | CER | Med-Recall | Dosierung | Kurz-Latenz (Ø) | Lang-RTF (Ø) | Stille-Halluz. | Gate-Urteil |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FastConformer 115M INT8** | 136 MB | **72.4 %** | 39.0 % | **28.1 %** | **8.7 %** | 133.8 ms | 0.022 | 0.0 % | `PATH_B_FINETUNE` |
| **Mediform Parakeet Medical DE INT8** | 670 MB | **39.2 %** | 16.2 % | **45.6 %** | **73.9 %** | 240.6 ms | 0.048 | 0.0 % | `PATH_B_FINETUNE` |
| **primeLine Whisper-Tiny DE INT8** | 61 MB | **132.0 %** | 97.5 % | **1.8 %** | **0.0 %** | 218.4 ms | 0.013 | 0.0 % | `PATH_B_FINETUNE` |

## Häufigste verfehlte Fachbegriffe je Engine

- **FastConformer 115M INT8:** mmHg (1×), Lungenarterienembolie (1×), Metoprolol (1×), Ramipril (1×), Röntgenthorax (1×), pneumonische (1×), Pleuraerguss (1×), Kranielle (1×), Computertomografie (1×), intrakraniellen (1×), Pantoprazol (1×), Troponin (1×), Kreatinin (1×), Druckschmerz (1×), L-Thyroxin (1×)
- **Mediform Parakeet Medical DE INT8:** Blutdruck (1×), Lungenarterienembolie (1×), Röntgenthorax (1×), Pleuraerguss (1×), Computertomografie (1×), intrakraniellen (1×), L-Thyroxin (1×), Hypothyreose (1×), Belastungsdyspnoe (1×), retrosternalem (1×), Vorhofflimmern (1×), mellitus (1×), Echokardiografie (1×), Pumpfunktion (1×), Ejektionsfraktion (1×)
- **primeLine Whisper-Tiny DE INT8:** Blutdruck (1×), mmHg (1×), Herzfrequenz (1×), Lungenarterienembolie (1×), Metoprolol (1×), Ramipril (1×), Röntgenthorax (1×), pneumonische (1×), Infiltrate (1×), Pleuraerguss (1×), Kranielle (1×), Computertomografie (1×), intrakraniellen (1×), Blutung (1×), Pantoprazol (1×)

## Alle 14 Clips im Wort-für-Wort-Vergleich (nach Post-Processing)

### `short-01` (short, 5.2 s)
- **Referenz:** Blutdruck 135 zu 85 mmHg, Herzfrequenz 72 pro Minute.
- **FastConformer 115M INT8** (WER 88.9 %, 148 ms): `Blutdruck unter fünfzig zu fünf achtzig Millimeter H Herzfrequenz zwanzig Schläge pro Minute.`
- **Mediform Parakeet Medical DE INT8** (WER 66.7 %, 268 ms): `RR 135/85 mmHg, Herzfrequenz, fanzierte Schläge pro Minute.`
- **primeLine Whisper-Tiny DE INT8** (WER 144.4 %, 227 ms): `Proconzentrum ist so vernachhaftig mit der AG jetzt ganz verdient die stege prominentatme.`

### `short-02` (short, 2.9 s)
- **Referenz:** Kein Hinweis auf eine akute Lungenarterienembolie.
- **FastConformer 115M INT8** (WER 50.0 %, 76 ms): `Keinen Hinweis auf eine akute Lungenartire Melodie.`
- **Mediform Parakeet Medical DE INT8** (WER 16.7 %, 166 ms): `Kein Hinweis auf eine akute Lungenartierenembolie.`
- **primeLine Whisper-Tiny DE INT8** (WER 133.3 %, 192 ms): `kann ich einfach eine gute Lösung als ich meine`

### `short-03` (short, 5.8 s)
- **Referenz:** Metoprolol 47,5 mg 1-0-1 sowie Ramipril 5 mg 1-0-0.
- **FastConformer 115M INT8** (WER 110.0 %, 168 ms): `Metropol wie sieben vierzig, fünf Milligramm 1-0-1, sowie im Raimipril fünf Milligramm eins.`
- **Mediform Parakeet Medical DE INT8** (WER 40.0 %, 349 ms): `Metoprolol 47,5 m sowie Ramipril 5 mg eins null`
- **primeLine Whisper-Tiny DE INT8** (WER 100.0 %, 412 ms): `mit To Pro Bowl für 57555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555555`

### `short-04` (short, 4.0 s)
- **Referenz:** Röntgenthorax ohne pneumonische Infiltrate oder Pleuraerguss.
- **FastConformer 115M INT8** (WER 83.3 %, 147 ms): `Röntgentors oder palmonische Infiltrate oder blaue Ergos.`
- **Mediform Parakeet Medical DE INT8** (WER 33.3 %, 202 ms): `Röntentorax ohne pneumonische Infiltrate oder Pleureergos`
- **primeLine Whisper-Tiny DE INT8** (WER 100.0 %, 201 ms): `contorrexunabhängig. Ultrachtentourist.`

### `short-05` (short, 5.2 s)
- **Referenz:** Kranielle Computertomografie ohne Nachweis einer intrakraniellen Blutung.
- **FastConformer 115M INT8** (WER 42.9 %, 162 ms): `Granielle Computertomographie ohne Nachweis einer intergraniellen Blutung.`
- **Mediform Parakeet Medical DE INT8** (WER 28.6 %, 268 ms): `Kranielle Computertomographie ohne Nachweis einer intergraniellen Blutung.`
- **primeLine Whisper-Tiny DE INT8** (WER 142.9 %, 198 ms): `kannier der Computer tock auf die Union und noch weiter.`

### `short-07` (short, 3.6 s)
- **Referenz:** Pantoprazol 40 mg 1-0-0 nüchtern vor dem Frühstück.
- **FastConformer 115M INT8** (WER 62.5 %, 109 ms): `Pantopatzol vierzig Milligramm eins neun nüchtern vor dem Frühstück.`
- **Mediform Parakeet Medical DE INT8** (WER 0.0 %, 217 ms): `Pantoprazol 40 mg 1-0-0 nüchtern vor dem Frühstück`
- **primeLine Whisper-Tiny DE INT8** (WER 100.0 %, 187 ms): `unterprozessive dich um um 19.`

### `short-08` (short, 7.2 s)
- **Referenz:** Hochsensitives Troponin T 18 ng/l, Kreatinin 1,1 mg/dl.
- **FastConformer 115M INT8** (WER 122.2 %, 172 ms): `Hochsensitive ist Thropolin T Acht Nanogramm polytacreatinin, eins, eins Milligramm pol dezid.`
- **Mediform Parakeet Medical DE INT8** (WER 66.7 %, 298 ms): `Hochsensitives Troponin T, 18 Nanog pro L, Kreatinin 1,1 m pro Dezil`
- **primeLine Whisper-Tiny DE INT8** (WER 100.0 %, 187 ms): `uchse nasitiversativen toppolitische 153.`

### `short-09` (short, 3.5 s)
- **Referenz:** Reizlose Wundverhältnisse ohne Druckschmerz oder Rötung.
- **FastConformer 115M INT8** (WER 33.3 %, 81 ms): `Reizlose Wundverhältnisse ohne Druck, Schmerz oder Rötung.`
- **Mediform Parakeet Medical DE INT8** (WER 0.0 %, 188 ms): `Reizlose Wundverhältnisse ohne Druckschmerz oder Rötung`
- **primeLine Whisper-Tiny DE INT8** (WER 66.7 %, 187 ms): `reizende Verhältnisse ohne Druck Schmerz oder Rötung.`

### `short-10` (short, 5.2 s)
- **Referenz:** L-Thyroxin 75 µg 1-0-0 bei bekannter Hypothyreose.
- **FastConformer 115M INT8** (WER 114.3 %, 142 ms): `L Tiroxin fünfundsiebzig Mikrogramm I Null Null bei bekannter Hypoteuryose.`
- **Mediform Parakeet Medical DE INT8** (WER 57.1 %, 208 ms): `Ltroxin fünfundsiebzig Mikrogramm 1-0-0 bei bekannter Hypotherose`
- **primeLine Whisper-Tiny DE INT8** (WER 71.4 %, 175 ms): `199 bei la Hypothyreose.`

### `long-01` (long, 15.2 s)
- **Referenz:** Anamnese: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern Abend bestehender Belastungsdyspnoe und retrosternalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes mellitus Typ 2.
- **FastConformer 115M INT8** (WER 37.5 %, 329 ms): `An am Niethedoppelpunkt der achtundsechzigjährige Patient steht sich notfallmäßig wegen seit gestern bestehender Belastungsdiskul und Rhizoständer Eindruckgefühl vor, an Vorerkrankungen bestehen eine adresle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes minute Typ zwei.`
- **Mediform Parakeet Medical DE INT8** (WER 18.8 %, 717 ms): `Anamnese-: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern bestehender Belastungsdysnö- und Rhythostendalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflemen sowie ein Diabetes myitis typ 2`
- **primeLine Whisper-Tiny DE INT8** (WER 93.8 %, 190 ms): `Anternetmentar Danken bestehen eine Artile.`

### `long-02` (long, 17.5 s)
- **Referenz:** Echokardiografie: Normal großer linker Ventrikel mit leichtgradig reduzierter systolischer Pumpfunktion, Ejektionsfraktion circa 48 Prozent. Geringgradige Mitralklappeninsuffizienz, kein Perikarderguss, keine intrakardialen Thromben.
- **FastConformer 115M INT8** (WER 61.9 %, 401 ms): `Editokardigarphie: normal großer Linka Windrika mit gleichgradig reduzierter historischer Punktfunktion, Editionsfraktion circa achtundvierzig Prozent., geringgradige Migralkappeninsuffizienz, kein perikade Großkomma, keine digital intrakardialen Thronben.`
- **Mediform Parakeet Medical DE INT8** (WER 52.4 %, 802 ms): `Echiokardiographie,:, normalgroßer, linker Ventrikel mit leichgradiger reduzierter systolischer Punktfunktion, Egitionsfraktion ca. 48 Prozentpunkt, geringradige Metralkappeninsuffizienz, kein Perikardiagros, keine intrakardialen Thromben,`
- **primeLine Whisper-Tiny DE INT8** (WER 390.5 %, 337 ms): `choogradige auch für die erste gute gute gute gute gute gute schöne. Ich habe gute gute schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne schöne`

### `long-03` (long, 24.2 s)
- **Referenz:** Entlassungsmedikation: Apixaban 5 mg 1-0-1, Torasemid 10 mg 1-0-0, Bisoprolol 2,5 mg 1-0-1, Candesartan 16 mg 1-0-0 und Atorvastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.
- **FastConformer 115M INT8** (WER 106.2 %, 532 ms): `Entlastungsmedikation,: Apicaran, fünf Milligramm, 1-0-1, Thora Semi, zehn Milligramm, eins Null Nullkomma Bize pro Null sind zwei, fünf Milligramm 1-1-0 eins Kandasator sechzehn Milligramm eins neun Null und in Atova Statin vierzig Milligramm Null Null I bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.`
- **Mediform Parakeet Medical DE INT8** (WER 25.0 %, 1189 ms): `Entlastungsmedikation,:, Apicaban, 5 mg 1-0-1, Thorazimid 10 mg 1-0-0, Bizoprolol 2,5 mg, Kandasatan 16 mg 1-0-0 und Atovastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und der Elektrolyte`
- **primeLine Whisper-Tiny DE INT8** (WER 84.4 %, 278 ms): `Lassensmeditation 5,191 155 Meditation 151 151 kann 1-1-1 1-1-1 1 1 gratis. Wir bitten im regelmässigigen Kontrolle der Redensationsparameter und der Elektriktritte.`

### `long-04` (long, 23.1 s)
- **Referenz:** Neurologischer Untersuchungsbefund: Patient wach, allseits orientiert, keine Aphasie oder Dysarthrie. Pupillen isokor und prompt lichtreagibel, kein Nystagmus, keine faziale Asymmetrie. Im Armhalteversuch kein Absinken, Muskeleigenreflexe seitengleich mittellebhaft auslösbar.
- **FastConformer 115M INT8** (WER 57.1 %, 457 ms): `Neurologischer Untersuchungsbefund: Patientwach, allseits orientiert, keine Aphasi oder Dysadri, Pupillen Isokor, Promptlichtreagebel, keine Syttakus, keine Fazialasymmetrie, im Armhalteversuch keinen Absinken, Muskeleigenreflex seien gleichmittel lebhaft auslösbar.`
- **Mediform Parakeet Medical DE INT8** (WER 75.0 %, 1151 ms): `Neurologischer Untersuchungsbewund: Patient wach, allseitsorientiert, keine Aphasie oder Dysathrie. Pupinisokon, keinen Stagmus, keine Fahrasymmetrie,. Armhalteversuch kein Absegen, Muskelrecht leiden gleich mit der lebhaft auslösbar.`
- **primeLine Whisper-Tiny DE INT8** (WER 96.4 %, 220 ms): `nookologische Untersuchungen zu befreundet. Patientweise kann man auch keine Ahnung verfallen.`

### `silence-02` (silence, 6.3 s)
- **Referenz:** (Stille)
- **FastConformer 115M INT8** (WER 0.0 %, 1 ms): ``
- **Mediform Parakeet Medical DE INT8** (WER 0.0 %, 1 ms): ``
- **primeLine Whisper-Tiny DE INT8** (WER 0.0 %, 1 ms): ``
