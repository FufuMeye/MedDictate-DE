"""Builds a comprehensive, browser-ready German Clinical Terminology Lexicon
from official BfArM catalogs hosted publicly on Hugging Face:
  - `FiscaAI/icd10gm-alpha` (89,150 official BfArM ICD-10-GM Alphabetisches Verzeichnis entries)
  - `stefan-m-lenz/ICDOPS-QA-2024` (518,116 official BfArM ICD-10-GM + OPS + ICD-O-3 entries)

Output: `ml/lexicon/klinik_terminologie_de.json`
  - `terms`: ~5,000 curated high-precision Greek/Latin & German clinical/surgical/anatomical terms
             (ICD-10-GM diagnoses, OPS surgeries/procedures, Latin anatomy) for phonetic post-processing
  - `trie_priority_terms`: ~800 highest-value surgical/anatomical/diagnostic terms for decoding-time
             BPE Token-Trie hotword biasing (paired with all 651 German INN drugs)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "ml" / "lexicon" / "klinik_terminologie_de.json"
DRUG_PATH = ROOT / "ml" / "lexicon" / "arzneistoffe_de_v2.json"

# High-precision medical suffixes, prefixes, and stems (filters out generic German words
# like "Krankheit", "Behandlung", "Abteilung", keeping genuine medical/surgical/anatomical terms)
MEDICAL_SHAPE_RE = re.compile(
    r"(?:"
    r"ektomie|tomie|stomie|skopie|grafie|graphie|plastik|dese|synthese|lysis|lyse|"
    r"pathie|itis|ose|osis|om|oma|ämie|urie|penie|zytose|megalie|stenose|"
    r"insuffizienz|embolie|thrombose|syndrom|infarkt|aneurysma|karzinom|sarkom|"
    r"lymphom|melanom|gliom|meningeom|adenom|papillom|lipom|myom|fibrom|"
    r"kardiomyopathie|neuropathie|nephropathie|retinopathie|enzephalopathie|"
    r"pneumonie|bronchitis|gastritis|kolitis|hepatitis|pankreatitis|nephritis|"
    r"meningitis|enzephalitis|myokarditis|endokarditis|perikarditis|vaskulitis|"
    r"fibrose|nekrose|sklerose|hypertrophie|atrophie|dysplasie|metaplasie|"
    r"kinese|metrie|plegie|parese|anopsie|phagie|pnoe|phasie|arthrie|ästhesie|"
    r"rrhagie|rrhoe|rrhö|ptose|spasmus|trophie|toxizität|peritoneum|thorax|"
    r"anastomose|sequester|amyloidose|granulozytose|kompartment|prothese|"
    r"pharyng|laryng|trache|bronch|ösophag|duoden|jejun|ileum|kolon|rektum|"
    r"pankreat|cholezyst|cholang|hepat|splen|nephr|ureter|vesik|prostat|"
    r"thyreoid|parathyreoid|hypophys|adrenal|ovar|uter|salping|hyster|"
    r"kranio|maxillo|mandibul|fazio|fazial|zygom|orbit|tympan|cochle|vestibul|"
    r"thorako|lumbal|zervikal|sakral|pelv|femoral|tibio|talar|fibul|humer|"
    r"ulnar|radial|karpal|tarsal|patell|menisk|synov|chondr|osteo|arthro|"
    r"myokutan|faszio|tendin|ligament|burs|kapsul|periost|endost|diaphys|epiphys|"
    r"brachial|axillar|inguinal|popliteal|subphren|retrostern|retroperiton|"
    r"intrakardial|intrakrani|intraventrik|intervertebr|paravertebr|"
    r"elektrophysiol|sonograf|sonograph|radiolog|histolog|zytolog|biopsie|"
    r"takotsubo|myasthen|diadocho|nystagm|atakt|atax|spastik|dystonie|"
    r"hemipelvek|hemikolek|hemipar|hemiple|hemithor|hemianop|hemisphär|"
    r"processus|tuberculum|foramen|ligamentum|spatium|fascia|plexus|nervus|nervi|"
    r"musculus|arteria|vena|ductus|articulatio|glandula|ganglion|vertebra|sternum|"
    r"clavicula|scapula|humerus|radius|ulna|femur|tibia|fibula|patella|calcaneus|"
    r"talus|pelvis|sacrum|coccygis|styloideus|coracoideus|acromion|olecranon|"
    r"trochanter|condylus|epicondylus|malleolus|acetabulum|labrum|meniscus"
    r")",
    re.IGNORECASE,
)

# Generic non-specialized German words to exclude even if they match a substring
EXCLUDED_GENERIC = {
    "sonstige", "sonstiger", "sonstiges", "sonstigen", "nicht", "näher", "bezeichnet",
    "bezeichnete", "anderorts", "klassifiziert", "klassifizierte", "komplikation",
    "komplikationen", "erkrankung", "erkrankungen", "krankheit", "krankheiten",
    "störung", "störungen", "verletzung", "verletzungen", "untersuchung", "behandlung",
    "operation", "maßnahmen", "maßnahme", "lokalisation", "neubildung", "bösartige",
    "gutartige", "unsicheren", "unbekannten", "verhaltens", "einschließlich", "ausgenommen",
    "durchführung", "entfernung", "darstellung", "versorgung", "anwendung", "verwendung",
    "infektion", "infektionen", "entzündung", "entzündungen", "veränderung", "veränderungen",
    "kompression", "fraktur", "luxation", "ruptur", "läsion", "tumor", "zyste",
    "abszess", "ödem", "erguss", "blutung", "schmerz", "schmerzen", "fieber",
    "patient", "patientin", "patienten", "diagnose", "befund", "therapie", "kontrolle",
    "komplikationslos", "unauffällig", "unauffällige", "beschwerden", "navigation",
    "verdeckung", "entlassung", "entlastung", "abgeklärt", "diskutiert", "durchgeführt",
    "interdisziplinäre", "fortgeschrittener", "fortgeschrittene", "rezidivierende",
    "chronische", "akute", "subakute", "primäre", "sekundäre", "bilaterale", "unilaterale",
    "proximale", "proximalen", "distale", "distalen", "laterale", "mediale", "ventrale",
    "dorsale", "kraniale", "kaudale", "oberflächliche", "tiefe", "offene", "geschlossene",
    "symptomatische", "asymptomatische", "idiopathische", "kongenitale", "hereditäre",
    "systemische", "lokalisierte", "generalisierte", "progrediente", "persistierende",
    "paroxysmale", "permanente", "komplette", "inkomplette", "partielle", "totale",
    "subtotale", "radikale", "konservative", "operative", "interventionelle", "medikamentöse",
    "intravenöse", "subkutane", "intramuskuläre", "perkutane", "transkutane",
    "elektronische", "automatische", "mechanische", "chemische", "thermische",
    "traumatische", "posttraumatische", "postoperative", "präoperative", "intraoperative",
    "infektiöse", "bakterielle", "virale", "mykotische", "parasitäre", "toxische",
    "allergische", "autoimmune", "metabolische", "endokrine", "vaskuläre", "ischämische",
    "hämorrhagische", "thrombotische", "embolische", "nekrotische", "fibrotische",
    "atrophische", "hypertrophe", "hyperplastische", "dysplastische", "neoplastische",
    "maligne", "benigne", "metastatische", "infiltrative", "erosive", "ulzerative",
    "stenosierende", "obstruktive", "restriktive", "exsudative", "proliferative",
    "degenerative", "inflammatorische", "rheumatische", "neurologische", "psychiatrische",
    "kardiologische", "pneumologische", "gastroenterologische", "nephrologische",
    "hämatologische", "onkologische", "orthopädische", "chirurgische", "urologische",
    "gynäkologische", "dermatologische", "ophthalmologische", "pädiatrische",
    "anatomische", "physiologische", "pathologische", "klinische", "diagnostische",
    "therapeutische", "prophylaktische", "palliative", "kurative", "adjuvante",
    "neoadjuvante", "rezidiv", "metastase", "metastasen", "lymphknoten", "gewebe",
    "knochen", "gelenk", "muskel", "sehne", "nerv", "gefäß", "arterie", "vene",
    "organ", "lunge", "herz", "leber", "niere", "milz", "magen", "darm", "gehirn",
    "rückenmark", "haut", "schleimhaut", "knorpel", "band", "kapsel", "drüse",
}

# Curated high-priority surgical, anatomical, neurological & internal medicine terms
# guaranteed to be included in both the full lexicon AND the decoding-time BPE Trie
CURATED_CLINICAL_TERMS = [
    # Chirurgie & Orthopädie / OPS
    "Hemipelvektomie", "Hemikolektomie", "Hemithyreoidektomie", "Hemilaryngektomie",
    "Pankreatikoduodenektomie", "Duodenopankreatektomie", "Cholezystektomie",
    "Thyreoidektomie", "Parathyreoidektomie", "Splenektomie", "Nephrektomie",
    "Zystektomie", "Prostatektomie", "Hysterektomie", "Adnexektomie", "Mastektomie",
    "Appendektomie", "Gastrektomie", "Ösophagektomie", "Pneumonektomie", "Lobektomie",
    "Segmentresektion", "Synovektomie", "Meniskektomie", "Diskektomie", "Laminektomie",
    "Kraniektomie", "Kraniotomie", "Thorakotomie", "Laparotomie", "Sternotomie",
    "Fasziotomie", "Tracheotomie", "Koniotomie", "Arthrotomie", "Osteotomie",
    "Arthrodese", "Spondylodese", "Tenodese", "Pleurodese", "Osteosynthese",
    "Endoprothese", "Hüftendoprothese", "Knieendoprothese", "Tympanoplastik",
    "Hernioplastik", "Fundoplikatio", "Anastomose", "Anastomosen", "Anastomoseninsuffizienz",
    "Defektdeckung", "Spalthauttransplantation", "Lappenplastik", "Kompartmentsyndrom",
    "kraniofaziale", "kraniofazial", "myokutanem", "myokutan", "arthroskopisch",
    "arthroskopische", "laparoskopisch", "laparoskopische", "thorakoskopisch",
    "endoskopisch", "tibiotalare", "tibiotalar", "winkelstabile", "Außenrotation",
    "Innenrotation", "Dorsalextension", "Plantarflexion", "Supination", "Pronation",
    # Anatomie (Latein & Deutsch)
    "Processus", "styloideus", "coracoideus", "spinosus", "transversus", "mastoideus",
    "Foramen", "intervertebrale", "magnum", "ovale", "obturatum",
    "Tuberculum", "majus", "minus", "Ligamentum", "hepatoduodenale", "cruciatum",
    "flavum", "patellae", "inguinale", "Fascia", "thoracolumbalis", "lata", "plantaris",
    "Spatium", "retropharyngeale", "parapharyngeale", "epidurale", "subarachnoidale",
    "Plexus", "brachialis", "lumbosacralis", "cervicalis", "choroideus",
    "Nervi", "laryngei", "recurrentes", "Nervus", "laryngeus", "recurrens", "vagus",
    "phrenicus", "facialis", "trigeminus", "ischiadicus", "femoralis", "peroneus",
    "tibialis", "medianus", "ulnaris", "radialis", "axillaris", "accessorius",
    "Humerus", "Clavicula", "Scapula", "Acetabulum", "Trochanter", "Olecranon",
    "Epicondylus", "Malleolus", "Calcaneus", "Patella", "Pfortader", "Gallengang",
    "Perikard", "Perikarderguss", "Pleuraerguss", "Pneumothorax", "Pneumoperitoneum",
    "Mediastinum", "Retroperitoneum", "subphrenische", "subphrenisch", "retrosternal",
    "retrosternalem", "intrakardialen", "intrakraniell", "intrakraniellen",
    # Neurologie
    "Diadochokinese", "Dysdiadochokinese", "Dysmetrie", "zerebelläre", "zerebellär",
    "Ataxie", "Aphasie", "Dysarthrie", "Dysphagie", "Dyspnoe", "Belastungsdyspnoe",
    "Orthopnoe", "Nystagmus", "Hemiparese", "Hemiplegie", "Tetraparese", "Paraparese",
    "Hemianopsie", "Myasthenia", "gravis", "Repetitionsstimulation", "Elektromyografie",
    "Elektroneurografie", "elektrophysiologisch", "elektrophysiologische",
    "Muskeleigenreflexe", "Armhalteversuch", "Finger-Nase-Versuch", "Knie-Hacke-Versuch",
    "Babinski", "Meningismus", "isokor", "lichtreagibel", "Asymmetrie", "Sequester",
    "Radikulopathie", "Polyneuropathie", "Enzephalopathie", "Meningoenzephalitis",
    "Subarachnoidalblutung", "Subduralhämatom", "Epiduralhämatom", "Sinusvenenthrombose",
    "Epilepsie", "Status", "epilepticus", "Parkinson", "Demenz", "Delir",
    # Innere Medizin, Kardiologie, Hämatologie, Pneumologie, GI
    "Takotsubo-Kardiomyopathie", "Kardiomyopathie", "Systemamyloidose", "Amyloidose",
    "Hepatosplenomegalie", "Splenomegalie", "Hepatomegalie", "Lymphadenopathie",
    "Agranulozytose", "Panzytopenie", "Thrombozytopenie", "Leukozytose", "Eosinophilie",
    "Retikulozytose", "Hämolyse", "Hämoglobin", "Hämatokrit", "Hämatom", "Hämorrhagie",
    "Hämodialyse", "Hämofiltration", "Vorhofflimmern", "Vorhofflattern", "Kammerflimmern",
    "Tachykardie", "Bradykardie", "Extrasystolie", "AV-Block", "Schenkelblock",
    "Koronarsyndrom", "Myokardinfarkt", "Herzinsuffizienz", "Ejektionsfraktion",
    "Mitralklappeninsuffizienz", "Aortenklappenstenose", "Trikuspidalklappeninsuffizienz",
    "Endokarditis", "Perikarditis", "Myokarditis", "Echokardiografie", "Elektrokardiogramm",
    "Koronarangiografie", "Lungenarterienembolie", "Lungenembolie", "Beinvenenthrombose",
    "Phlebothrombose", "Arteriosklerose", "Aortenaneurysma", "Aortendissektion",
    "Hypertonie", "Hypotonie", "Hypercholesterinämie", "Hypertriglyzeridämie",
    "Hyperkaliämie", "Hypokaliämie", "Hyponatriämie", "Hyperkalzämie", "Hypoglykämie",
    "Hyperglykämie", "Ketoazidose", "Laktatazidose", "Hypothyreose", "Hyperthyreose",
    "Thyreoiditis", "Nebenniereninsuffizienz", "Phäochromozytom", "Akromegalie",
    "Ösophagogastroduodenoskopie", "Koloskopie", "Bronchoskopie", "Endosonografie",
    "Cholezystolithiasis", "Choledocholithiasis", "Cholangitis", "Pankreatitis",
    "Leberzirrhose", "Aszites", "Ösophagusvarizen", "Divertikulitis", "Appendizitis",
    "Peritonitis", "Ileus", "Subileus", "Gastritis", "Refluxösophagitis", "Ulkus",
    "Pneumonie", "Exazerbation", "Bronchiektasen", "Lungenfibrose", "Sarkoidose",
    "Tuberkulose", "Sepsis", "Septikämie", "Bakteriämie", "Antibiogramm",
    "Niereninsuffizienz", "Glomerulonephritis", "Pyelonephritis", "Urolithiasis",
    "Nephrolithiasis", "Hydronephrose", "Retentionsparameter", "Kreatinin", "Harnstoff",
    "Elektrolyte", "Troponin", "Procalcitonin", "D-Dimere", "Bilirubin", "Transaminasen",
    "Computertomografie", "Magnetresonanztomografie", "Szintigrafie", "Sonografie",
    "Röntgenthorax", "Infiltrate", "Staging", "Fernmetastasen", "Lokalrezidiv",
    "Tumorkonferenz", "Chemotherapie", "Immuntherapie", "Strahlentherapie",
    "Antikoagulation", "Thromboembolieprophylaxe", "Analgesie", "Antiemese",
    "Ballooningmorphologie", "apikale", "sonographisch", "sonografisch",
]

TOKEN_RE = re.compile(r"\b[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß-]{6,38}\b")


def extract_bfarm_terms() -> Counter[str]:
    counts: Counter[str] = Counter()

    # 1. Official BfArM ICD-10-GM Alphabetisches Verzeichnis (89,150 rows)
    icd_pq = hf_hub_download("FiscaAI/icd10gm-alpha", "data/train-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(icd_pq, columns=["associated_text"])
    for text in tbl["associated_text"].to_pylist():
        if not text:
            continue
        for m in TOKEN_RE.finditer(text):
            tok = m.group(0).strip("-")
            if len(tok) < 8 or "--" in tok:
                continue
            low = tok.lower()
            if low in EXCLUDED_GENERIC:
                continue
            if MEDICAL_SHAPE_RE.search(tok):
                counts[tok] += 2  # Weight official alpha entries cleanly
    del tbl

    # 2. Official BfArM ICD-10-GM + OPS + ICD-O-3 QA catalog (518,116 rows — quoted medical phrases)
    ops_pq = hf_hub_download("stefan-m-lenz/ICDOPS-QA-2024", "data/train-00000-of-00001.parquet", repo_type="dataset")
    pf = pq.ParquetFile(ops_pq)
    quote_re = re.compile(r'"([^"]{6,180})"')
    for rg in range(pf.num_row_groups):
        sub_tbl = pf.read_row_group(rg, columns=["question"])
        for q in sub_tbl["question"].to_pylist():
            if not q:
                continue
            for qm in quote_re.finditer(q):
                phrase = qm.group(1)
                for m in TOKEN_RE.finditer(phrase):
                    tok = m.group(0).strip("-")
                    if len(tok) < 8 or "--" in tok:
                        continue
                    low = tok.lower()
                    if low in EXCLUDED_GENERIC:
                        continue
                    if MEDICAL_SHAPE_RE.search(tok):
                        counts[tok] += 1
        del sub_tbl

    return counts


def main() -> None:
    print("Extrahiere offizielle deutsche BfArM ICD-10-GM + OPS Terminologie...")
    counts = extract_bfarm_terms()

    # Deduplicate case-insensitively, preferring capitalized German nouns / canonical spelling
    by_lower: dict[str, tuple[str, int]] = {}
    for tok, cnt in counts.items():
        low = tok.lower()
        prev = by_lower.get(low)
        if prev is None:
            by_lower[low] = (tok, cnt)
        else:
            prev_tok, prev_cnt = prev
            # Prefer capitalized noun form if frequencies are close, or higher-frequency form
            best_tok = tok if (cnt > prev_cnt or (tok[0].isupper() and not prev_tok[0].isupper())) else prev_tok
            by_lower[low] = (best_tok, prev_cnt + cnt)

    # Load existing 651 drugs so we don't duplicate them needlessly in the clinical terminology list
    drug_data = json.loads(DRUG_PATH.read_text(encoding="utf-8"))
    existing_drugs = {
        w.strip().lower()
        for k in ("primary_substances", "additional_representatives", "combinations", "vaccines")
        for w in drug_data.get(k, [])
    }

    # Always force-include curated clinical/surgical/anatomical terms with highest priority
    curated_lowers = set()
    curated_clean: list[str] = []
    for term in CURATED_CLINICAL_TERMS:
        t = term.strip()
        if t and t.lower() not in curated_lowers:
            curated_lowers.add(t.lower())
            curated_clean.append(t)

    # Sort extracted BfArM terms by frequency descending, filter out noise/rare typos (freq >= 3)
    ranked_bfarm = [
        (tok, cnt)
        for low, (tok, cnt) in by_lower.items()
        if cnt >= 3 and low not in existing_drugs and low not in curated_lowers and not tok.endswith("-")
    ]
    ranked_bfarm.sort(key=lambda x: (-x[1], x[0]))

    # Keep top 4,500 official BfArM ICD-10-GM + OPS terms + all curated terms -> ~4,800 high-value clinical terms!
    top_bfarm_terms = [tok for tok, _ in ranked_bfarm[:4500]]
    all_terms = curated_clean + top_bfarm_terms

    # Top ~900 priority terms for decoding-time BPE Token-Trie (curated + top 600 BfArM OPS/ICD terms >= 9 chars)
    trie_priority = list(curated_clean)
    seen_trie = {t.lower() for t in trie_priority}
    for tok, _ in ranked_bfarm:
        if len(trie_priority) >= 950:
            break
        if len(tok) >= 9 and tok.lower() not in seen_trie:
            seen_trie.add(tok.lower())
            trie_priority.append(tok)

    payload = {
        "version": "1.0",
        "sources": [
            "BfArM ICD-10-GM Alphabetisches Verzeichnis (FiscaAI/icd10gm-alpha)",
            "BfArM ICD-10-GM + OPS + ICD-O-3 (stefan-m-lenz/ICDOPS-QA-2024)",
            "Curated German Surgical/Anatomical/Neurological Terminology",
        ],
        "total_terms": len(all_terms),
        "trie_priority_count": len(trie_priority),
        "trie_priority_terms": trie_priority,
        "terms": all_terms,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Gespeichert: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"     Gesamtbegriffe: {len(all_terms)} | Trie-Priorität: {len(trie_priority)}")
    print("     Beispiele aus BfArM:", top_bfarm_terms[:25])


if __name__ == "__main__":
    main()
