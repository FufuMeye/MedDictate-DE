# Vorher vs. Nachher: Med-FastConformer 115M (14 echte Aufnahmen)

| Modell | Größe | WER | CER | Med-Recall | Dosierung | Kurz (Ø) | Lang-RTF | Stille-Halluz. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FastConformer 115M (Baseline VORHER)** | 136 MB | **72.4 %** | 39.0 % | **28.1 %** | **8.7 %** | 146.3 ms | 0.023 | 0.0 % |
| **Med-FastConformer 115M (GEFINETUNT)** | 136 MB | **67.4 %** | 36.4 % | **28.1 %** | **0.0 %** | 123.3 ms | 0.023 | 0.0 % |
| **Mediform Parakeet Medical DE INT8** | 933 MB | **39.2 %** | 16.2 % | **45.6 %** | **73.9 %** | 254.9 ms | 0.051 | 0.0 % |

## Alle 14 Clips im Wort-für-Wort-Vergleich

### `short-01` (short, 5.2 s)
- **Referenz:** Blutdruck 135 zu 85 mmHg, Herzfrequenz 72 pro Minute.
- **Baseline 115M** (WER 88.9 %): `Blutdruck unter fünfzig zu fünf achtzig Millimeter H Herzfrequenz zwanzig Schläge pro Minute.`
- **GEFINETUNT 115M** (WER 133.3 %, 130 ms): `Blutdruckkonda von dreißig zu vermacht ich minimierte Herz für Kennzeichens waren, ich läge pro Minute.`
- **Parakeet 627M** (WER 66.7 %): `RR 135/85 mmHg, Herzfrequenz, fanzierte Schläge pro Minute.`

### `short-02` (short, 2.9 s)
- **Referenz:** Kein Hinweis auf eine akute Lungenarterienembolie.
- **Baseline 115M** (WER 50.0 %): `Keinen Hinweis auf eine akute Lungenartire Melodie.`
- **GEFINETUNT 115M** (WER 33.3 %, 92 ms): `Keinen Hinweis auf eine akute Notarinembolie.`
- **Parakeet 627M** (WER 16.7 %): `Kein Hinweis auf eine akute Lungenartierenembolie.`

### `short-03` (short, 5.8 s)
- **Referenz:** Metoprolol 47,5 mg 1-0-1 sowie Ramipril 5 mg 1-0-0.
- **Baseline 115M** (WER 110.0 %): `Metropol wie sieben vierzig, fünf Milligramm 1-0-1, sowie im Raimipril fünf Milligramm eins.`
- **GEFINETUNT 115M** (WER 90.0 %, 155 ms): `Methoden fünf Milligramm sowie raipel fünf Milligramm`
- **Parakeet 627M** (WER 40.0 %): `Metoprolol 47,5 m sowie Ramipril 5 mg eins null`

### `short-04` (short, 4.0 s)
- **Referenz:** Röntgenthorax ohne pneumonische Infiltrate oder Pleuraerguss.
- **Baseline 115M** (WER 83.3 %): `Röntgentors oder palmonische Infiltrate oder blaue Ergos.`
- **GEFINETUNT 115M** (WER 66.7 %, 111 ms): `Röntgentors oder Perminische Infiltrate oder Plaueragos`
- **Parakeet 627M** (WER 33.3 %): `Röntentorax ohne pneumonische Infiltrate oder Pleureergos`

### `short-05` (short, 5.2 s)
- **Referenz:** Kranielle Computertomografie ohne Nachweis einer intrakraniellen Blutung.
- **Baseline 115M** (WER 42.9 %): `Granielle Computertomographie ohne Nachweis einer intergraniellen Blutung.`
- **GEFINETUNT 115M** (WER 42.9 %, 134 ms): `Granielle Computertomographie ohne Nachweis einer intergraniellen Blutung`
- **Parakeet 627M** (WER 28.6 %): `Kranielle Computertomographie ohne Nachweis einer intergraniellen Blutung.`

### `short-07` (short, 3.6 s)
- **Referenz:** Pantoprazol 40 mg 1-0-0 nüchtern vor dem Frühstück.
- **Baseline 115M** (WER 62.5 %): `Pantopatzol vierzig Milligramm eins neun nüchtern vor dem Frühstück.`
- **GEFINETUNT 115M** (WER 50.0 %, 97 ms): `Pantoprazol vierzig Milligrammsüchter vor dem Frühstück.`
- **Parakeet 627M** (WER 0.0 %): `Pantoprazol 40 mg 1-0-0 nüchtern vor dem Frühstück`

### `short-08` (short, 7.2 s)
- **Referenz:** Hochsensitives Troponin T 18 ng/l, Kreatinin 1,1 mg/dl.
- **Baseline 115M** (WER 122.2 %): `Hochsensitive ist Thropolin T Acht Nanogramm polytacreatinin, eins, eins Milligramm pol dezid.`
- **GEFINETUNT 115M** (WER 88.9 %, 173 ms): `Hochsensitive Thropolin T Acht Nanogrammpoliter Creatin Idegram`
- **Parakeet 627M** (WER 66.7 %): `Hochsensitives Troponin T, 18 Nanog pro L, Kreatinin 1,1 m pro Dezil`

### `short-09` (short, 3.5 s)
- **Referenz:** Reizlose Wundverhältnisse ohne Druckschmerz oder Rötung.
- **Baseline 115M** (WER 33.3 %): `Reizlose Wundverhältnisse ohne Druck, Schmerz oder Rötung.`
- **GEFINETUNT 115M** (WER 0.0 %, 96 ms): `Reizlose Wundverhältnisse ohne Druckschmerz oder Rötung.`
- **Parakeet 627M** (WER 0.0 %): `Reizlose Wundverhältnisse ohne Druckschmerz oder Rötung`

### `short-10` (short, 5.2 s)
- **Referenz:** L-Thyroxin 75 µg 1-0-0 bei bekannter Hypothyreose.
- **Baseline 115M** (WER 114.3 %): `L Tiroxin fünfundsiebzig Mikrogramm I Null Null bei bekannter Hypoteuryose.`
- **GEFINETUNT 115M** (WER 100.0 %, 124 ms): `Eltiroxin fünf Siebzig Mikrogramm Ilka Hypotheriose`
- **Parakeet 627M** (WER 57.1 %): `Ltroxin fünfundsiebzig Mikrogramm 1-0-0 bei bekannter Hypotherose`

### `long-01` (long, 15.2 s)
- **Referenz:** Anamnese: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern Abend bestehender Belastungsdyspnoe und retrosternalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes mellitus Typ 2.
- **Baseline 115M** (WER 37.5 %): `An am Niethedoppelpunkt der achtundsechzigjährige Patient steht sich notfallmäßig wegen seit gestern bestehender Belastungsdiskul und Rhizoständer Eindruckgefühl vor, an Vorerkrankungen bestehen eine adresle Hypertonie, ein persistierendes Vorhofflimmern sowie ein Diabetes minute Typ zwei.`
- **GEFINETUNT 115M** (WER 50.0 %, 349 ms): `Annete: der acht und sechzig jährige Patientin notfallmäßig wegen seit gestern bestehender Belastungsnöl und rötostären Druckgefühl vor Anforderkrankungen bestehen eine adritonie, ein persistierendes Vorhofflimmern sowie ein Diabetes mytholosty`
- **Parakeet 627M** (WER 18.8 %): `Anamnese-: Der 68-jährige Patient stellt sich notfallmäßig wegen seit gestern bestehender Belastungsdysnö- und Rhythostendalem Druckgefühl vor. An Vorerkrankungen bestehen eine arterielle Hypertonie, ein persistierendes Vorhofflemen sowie ein Diabetes myitis typ 2`

### `long-02` (long, 17.5 s)
- **Referenz:** Echokardiografie: Normal großer linker Ventrikel mit leichtgradig reduzierter systolischer Pumpfunktion, Ejektionsfraktion circa 48 Prozent. Geringgradige Mitralklappeninsuffizienz, kein Perikarderguss, keine intrakardialen Thromben.
- **Baseline 115M** (WER 61.9 %): `Editokardigarphie: normal großer Linka Windrika mit gleichgradig reduzierter historischer Punktfunktion, Editionsfraktion circa achtundvierzig Prozent., geringgradige Migralkappeninsuffizienz, kein perikade Großkomma, keine digital intrakardialen Thronben.`
- **GEFINETUNT 115M** (WER 76.2 %, 411 ms): `ECHO Kadegraphie: normal großer Linkapiradig reduzierter dystriktischer Pumption, Exionsfraktion zirka acht und vierzig., geringgradige Migralkappeninsuffizienzkomma, kein Perika, keine egitarditradialen Thromben.`
- **Parakeet 627M** (WER 52.4 %): `Echiokardiographie,:, normalgroßer, linker Ventrikel mit leichgradiger reduzierter systolischer Punktfunktion, Egitionsfraktion ca. 48 Prozentpunkt, geringradige Metralkappeninsuffizienz, kein Perikardiagros, keine intrakardialen Thromben,`

### `long-03` (long, 24.2 s)
- **Referenz:** Entlassungsmedikation: Apixaban 5 mg 1-0-1, Torasemid 10 mg 1-0-0, Bisoprolol 2,5 mg 1-0-1, Candesartan 16 mg 1-0-0 und Atorvastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.
- **Baseline 115M** (WER 106.2 %): `Entlastungsmedikation,: Apicaran, fünf Milligramm, 1-0-1, Thora Semi, zehn Milligramm, eins Null Nullkomma Bize pro Null sind zwei, fünf Milligramm 1-1-0 eins Kandasator sechzehn Milligramm eins neun Null und in Atova Statin vierzig Milligramm Null Null I bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.`
- **GEFINETUNT 115M** (WER 68.8 %, 574 ms): `Entlassungsmedikation: Appicarillogramms Null eins Commatorsemid c Milligramm, einsopult zweikommasat migramsovacatin vierzig Milligramm Null Wir bitten um regelmäßige Kontrolle der Retentionsparameter und Elektrolyte.`
- **Parakeet 627M** (WER 25.0 %): `Entlastungsmedikation,:, Apicaban, 5 mg 1-0-1, Thorazimid 10 mg 1-0-0, Bizoprolol 2,5 mg, Kandasatan 16 mg 1-0-0 und Atovastatin 40 mg 0-0-1. Wir bitten um regelmäßige Kontrolle der Retentionsparameter und der Elektrolyte`

### `long-04` (long, 23.1 s)
- **Referenz:** Neurologischer Untersuchungsbefund: Patient wach, allseits orientiert, keine Aphasie oder Dysarthrie. Pupillen isokor und prompt lichtreagibel, kein Nystagmus, keine faziale Asymmetrie. Im Armhalteversuch kein Absinken, Muskeleigenreflexe seitengleich mittellebhaft auslösbar.
- **Baseline 115M** (WER 57.1 %): `Neurologischer Untersuchungsbefund: Patientwach, allseits orientiert, keine Aphasi oder Dysadri, Pupillen Isokor, Promptlichtreagebel, keine Syttakus, keine Fazialasymmetrie, im Armhalteversuch keinen Absinken, Muskeleigenreflex seien gleichmittel lebhaft auslösbar.`
- **GEFINETUNT 115M** (WER 67.9 %, 521 ms): `Neurologischer Untersuchungsbefund: Patient wahr, allseits orientiert, keine Aphasi oder Dyadri. Pupilleen Isokor, promptlichtreagil, keine Stag keine Faszialasymotrikomma im Armhalteversuch keinen absoluten, Muskeleigenflixt seiten gleich mit der Lebhaftigkeit auslösbar.`
- **Parakeet 627M** (WER 75.0 %): `Neurologischer Untersuchungsbewund: Patient wach, allseitsorientiert, keine Aphasie oder Dysathrie. Pupinisokon, keinen Stagmus, keine Fahrasymmetrie,. Armhalteversuch kein Absegen, Muskelrecht leiden gleich mit der lebhaft auslösbar.`

### `silence-02` (silence, 6.3 s)
- **Referenz:** (Stille)
- **Baseline 115M** (WER 0.0 %): ``
- **GEFINETUNT 115M** (WER 0.0 %, 1 ms): ``
- **Parakeet 627M** (WER 0.0 %): ``
