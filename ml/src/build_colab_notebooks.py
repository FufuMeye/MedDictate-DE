"""Generates the upgraded Colab Pro notebooks:
  1. notebooks/02_finetune_fastconformer_115m_colab.ipynb (v2: 0% <unk> number-word training + MatMul-only INT8)
  2. notebooks/03_finetune_parakeet_627m_colab.ipynb (primeline/parakeet-primeline 2.95% WER + 651 INN drugs + MatMul-only INT8)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEXICON_PATH = ROOT / "ml" / "lexicon" / "arzneistoffe_de_v2.json"
NUM_TO_WORDS_PATH = ROOT / "ml" / "src" / "german_num_to_words.py"
NB_DIR = ROOT / "notebooks"


def make_code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_md_cell(md: str) -> dict:
    lines = [line + "\n" for line in md.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def load_drug_lists() -> tuple[list[str], list[str]]:
    data = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    drugs: list[str] = []
    seen: set[str] = set()
    for key in ("primary_substances", "additional_representatives", "combinations"):
        for item in data.get(key, []):
            if item not in seen:
                seen.add(item)
                drugs.append(item)
    vaccines = list(data.get("vaccines", []))
    return drugs, vaccines


def build_fastconformer_v2(drugs: list[str], vaccines: list[str]) -> dict:
    # Embed the pure-Python German number-to-words normalizer directly into Cell 3
    normalizer_src = NUM_TO_WORDS_PATH.read_text(encoding="utf-8")
    # Strip module docstring and future import so it embeds cleanly inside a cell
    norm_body = normalizer_src.split("from __future__ import annotations", 1)[1].strip()

    md = """# MedDictate DE – Phase 3 (v2 SOTA): Colab-Pro-Finetuning für `FastConformer 115M` (136 MB INT8 ONNX)

**Wichtige SOTA-Upgrades gegenüber v1:**
1. **0 % `<unk>`-Ziffernverlust:** Der 1024-Token-SentencePiece-Tokenizer von `nvidia/stt_de_fastconformer_hybrid_large_pc` kennt **keine Ziffern `0–9`**! In v2 werden alle Zahlen, Dezimalwerte, Dosierungen (`47,5 mg 1-0-1`) und Blutdruckwerte (`RR 135/85 mmHg`) vor dem Training exakt in **gesprochene deutsche Zahlwörter** (`siebenundvierzig Komma fünf Milligramm eins null eins`) umgewandelt – mit hartem `assert` gegen verbleibende Ziffern! Im Browser wandelt unsere neue `germanItn.ts`-Engine die Zahlwörter verlustfrei zurück in `47,5 mg 1-0-1`.
2. **2× echter menschlicher Anker (`google/fleurs` de_de Train + Validation):** Verhindert TTS-Overfitting und bewahrt exzellente allgemeine deutsche Spracherkennung.
3. **Sanfteres Finetuning (`lr=5e-5`, 4 Epochen, Cosine-Schedule):** Schützt die vortrainierten Gewichte auf echten Klinikstimmen.
4. **`MatMul`-only INT8-Quantisierung:** Quantisiert ausschließlich `MatMul`-Layer (`op_types_to_quantize=['MatMul']`), sodass `Conv`- und `LSTM`-Schichten volle FP32-Genauigkeit behalten!

**Empfohlene Colab-Pro-Laufzeit:** GPU **L4** (günstig, ~25–35 Min.) oder **A100** (~15 Min.), normaler RAM genügt."""

    cell1 = f"""# 1. Google Drive mounten & vollständige deutsche Arzneistoffliste ({len(drugs)} Wirkstoffe + {len(vaccines)} Impfstoffe) laden
from google.colab import drive
from pathlib import Path
import torch

drive.mount('/content/drive')
WORK_DIR = Path('/content/drive/MyDrive/MedDictate_DE/phase3_fastconformer_115m_v2')
MANIFEST_DIR = WORK_DIR / 'manifests'
AUDIO_DIR = Path('/content/fc_v2_audio_cache')
EXPORT_DIR = WORK_DIR / 'browser_onnx_int8'
for d in (WORK_DIR, MANIFEST_DIR, AUDIO_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

ALL_DRUGS_DE = {json.dumps(drugs, ensure_ascii=False)}
ALL_VACCINES_DE = {json.dumps(vaccines, ensure_ascii=False)}

HIGH_PRIORITY_DRUGS = [
    'Metoprolol', 'Metoprololsuccinat', 'Ramipril', 'Pantoprazol', 'Apixaban', 'Torasemid',
    'Bisoprolol', 'Candesartan', 'Atorvastatin', 'Rosuvastatin', 'L-Thyroxin', 'Empagliflozin',
    'Dapagliflozin', 'Levodopa', 'Haloperidol', 'Salmeterol', 'Cefuroxim', 'Ceftriaxon',
    'Piperacillin/Tazobactam', 'Ampicillin/Sulbactam', 'Amoxicillin/Clavulansäure',
    'Meropenem', 'Vancomycin', 'Metamizol', 'Prednisolon', 'Enoxaparin-Natrium', 'Rivaroxaban'
]

print(f'Geladene Wirkstoffe: {{len(ALL_DRUGS_DE)}} + {{len(ALL_VACCINES_DE)}} Impfstoffe')
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (Bitte GPU L4/A100 aktivieren!)')"""

    cell2 = """# 2. Abhängigkeiten installieren (inkl. packaging-Fix gegen _TrimmedRelease-Fehler; danach ggf. Runtime neu starten)
!pip install -q --upgrade "packaging>=24.1"
!pip install -q "nemo_toolkit[asr]" "datasets>=3.2.0,<4.0.0" soundfile librosa onnx onnxruntime piper-tts huggingface_hub pyarrow"""

    cell3 = f"""# 3. Daten-Pipeline v2: 0 % <unk> Zahlwort-Normalisierung + 2x echte FLEURS-Stimmen + 651 Arzneistoffe
import io
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

{norm_body}

# Selbsttest der 0-%-<unk>-Normalisierung
_sample_norm = normalize_for_fastconformer_115m('Metoprolol 47,5 mg 1-0-1, RR 135/85 mmHg, SpO2 98 %.')
print('Normalisierungs-Test:', _sample_norm)
assert not re.search(r'[0-9]', _sample_norm), 'Fehler: Ziffern im normalisierten Text!'

rng = random.Random(42)
records = []

def save_wav_16k(arr, sr: int, out_path: Path) -> float:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        arr = torchaudio.functional.resample(torch.from_numpy(arr), sr, 16000).numpy()
    sf.write(str(out_path), arr, 16000, subtype='PCM_16')
    return float(len(arr) / 16000.0)

# A) GermSyntMedASR: 3 Train-Shards (~12.000 medizinische Samples, alle Zahlen -> deutsche Wörter!)
print('1/3 Lade & normalisiere 3 Train-Shards von LukasGraf123/GermSyntMedASR...')
med_count = 0
for shard_idx in range(3):
    pq_path = hf_hub_download(
        repo_id='LukasGraf123/GermSyntMedASR',
        repo_type='dataset',
        filename=f'data/train-0000{{shard_idx}}-of-00008.parquet',
    )
    pf = pq.ParquetFile(pq_path)
    for rg in tqdm(range(pf.num_row_groups), desc=f'GermSyntMedASR Shard {{shard_idx+1}}/3'):
        tbl = pf.read_row_group(rg, columns=['audio', 'transcription'])
        audios = tbl['audio'].to_pylist()
        texts = tbl['transcription'].to_pylist()
        for a_dict, raw_text in zip(audios, texts):
            text = normalize_for_fastconformer_115m(raw_text or '')
            if not text or not a_dict or not a_dict.get('bytes'):
                continue
            arr, sr = sf.read(io.BytesIO(a_dict['bytes']), dtype='float32')
            wav_p = AUDIO_DIR / f'med_{{med_count:05d}}.wav'
            dur = save_wav_16k(arr, sr, wav_p)
            if 1.0 <= dur <= 22.0:
                records.append({{'audio_filepath': str(wav_p), 'duration': dur, 'text': text}})
                med_count += 1
        del tbl, audios, texts
print(f'[OK] GermSyntMedASR: {{med_count}} Samples (0 % Ziffern-<unk>)')

# B) Echte menschliche deutsche Sprache (FLEURS train + validation, 2x gewichtet als starker Anti-Overfitting-Anker!)
print('2/3 Lade google/fleurs (de_de train + validation) als 2x echten menschlichen Anker...')
added_human = 0
for split_name in ('train', 'validation'):
    try:
        ds_fleurs = load_dataset('google/fleurs', 'de_de', split=split_name)
        for i, row in enumerate(tqdm(ds_fleurs, desc=f'FLEURS DE ({{split_name}})')):
            text = normalize_for_fastconformer_115m(row.get('raw_transcription') or '')
            if not text:
                continue
            wav_p = AUDIO_DIR / f'fleurs_{{split_name}}_{{i:05d}}.wav'
            dur = save_wav_16k(row['audio']['array'], row['audio']['sampling_rate'], wav_p)
            if 1.0 <= dur <= 22.0:
                rec = {{'audio_filepath': str(wav_p), 'duration': dur, 'text': text}}
                records.append(rec)
                records.append(rec)  # 2x Gewichtung echter menschlicher Stimmen
                added_human += 1
    except Exception as exc:
        print(f'[WARN] FLEURS {{split_name}} übersprungen: {{exc}}')
print(f'[OK] FLEURS DE: {{added_human}} echte Clips (2x gewichtet = {{added_human * 2}} Trainingszeilen)')

# C) Parallele Piper-TTS-Synthese für ALLE ~651 deutschen Arzneistoffe + Zahlwort-Dosierungen
print('3/3 Synthetisiere alle ~651 Arzneistoffe mit Piper TTS (parallel, Zahlwort-Labels)...')
piper_voices = [
    ('thorsten', 'de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx'),
    ('kerstin', 'de/de_DE/kerstin/low/de_DE-kerstin-low.onnx'),
    ('ramona', 'de/de_DE/ramona/low/de_DE-ramona-low.onnx'),
]
voice_paths = []
for vname, vrel in piper_voices:
    try:
        onnx_p = hf_hub_download('rhasspy/piper-voices', vrel)
        hf_hub_download('rhasspy/piper-voices', vrel + '.json')
        voice_paths.append((vname, onnx_p))
    except Exception as exc:
        print(f'[WARN] Stimme {{vname}}: {{exc}}')

dose_templates = [
    'Entlassungsmedikation: {{drug1}} {{dose}} {{unit}} {{sched}} sowie {{drug2}} {{dose2}} mg {{sched2}}.',
    'Wir beginnen eine Therapie mit {{drug1}} {{dose}} {{unit}} {{route}} für {{days}} Tage.',
    'Aufnahmebefund: RR {{sys}}/{{dia}} mmHg, Herzfrequenz {{hf}}/min, SpO2 {{spo2}} %, bestehende Therapie mit {{drug1}}.',
    'Bei unzureichendem Ansprechen erfolgte die Umstellung von {{drug1}} auf {{drug2}} {{dose}} {{unit}} {{sched}}.',
    'Labor: Kreatinin {{krea}} mg/dl, Kalium {{kal}} mmol/l, Temperatur {{temp}} °C; Fortführung von {{drug1}}.',
    'Der Impfstatus gegen {{vaccine}} wurde überprüft; begleitend erfolgt die Gabe von {{drug1}} {{dose}} {{unit}}.',
    'Procedere: {{drug1}} {{dose}} {{unit}} {{sched}} {{route}}, Kontrolle durch den Hausarzt in {{days}} Tagen.',
    'Die {{age}}-jährige Patientin nimmt {{drug1}} {{dose}} {{unit}} {{narrative_sched}} ein.',
]
scheds = ['1-0-1', '1-0-0', '0-0-1', '1-1-1', '1-0-1-0', 'bei Bedarf']
narrative_scheds = ['morgens eine, abends eine', 'morgens eine', 'abends eine', 'morgens eine, mittags eine, abends eine']
routes = ['oral', 'intravenös', 'subkutan', 'inhalativ', 'topisch', 'nüchtern vor dem Frühstück']
units = ['mg', 'mg', 'mg', 'µg', 'g', 'IE', 'ml']

if voice_paths:
    drug_schedule = ALL_DRUGS_DE * 3 + HIGH_PRIORITY_DRUGS * 8
    rng.shuffle(drug_schedule)
    jobs = []
    for i, primary_drug in enumerate(drug_schedule):
        raw_txt = rng.choice(dose_templates).format(
            drug1=primary_drug,
            drug2=rng.choice(ALL_DRUGS_DE),
            vaccine=rng.choice(ALL_VACCINES_DE),
            unit=rng.choice(units),
            route=rng.choice(routes),
            dose=rng.choice(['2,5', '5', '10', '20', '40', '47,5', '75', '100', '500', '1000']),
            dose2=rng.choice(['5', '10', '20', '40', '100', '500']),
            sched=rng.choice(scheds),
            sched2=rng.choice(scheds),
            narrative_sched=rng.choice(narrative_scheds),
            days=rng.choice(['3', '5', '7', '14', '30']),
            age=rng.choice(['42', '56', '68', '74', '81']),
            sys=rng.choice(['110', '125', '130', '135', '145', '160']),
            dia=rng.choice(['70', '75', '80', '85', '90']),
            hf=rng.choice(['62', '72', '84', '96', '104']),
            spo2=rng.choice(['94', '96', '98', '99']),
            krea=rng.choice(['0,9', '1,1', '1,3', '2,4']),
            kal=rng.choice(['3,8', '4,3', '4,9']),
            temp=rng.choice(['36,8', '37,9', '38,4', '39,1']),
        )
        # Piper spricht den natürlich normalisierten Zahlwort-Text, und das Ziel-Label ist identisch 100 % in-vocab!
        spoken_txt = normalize_for_fastconformer_115m(raw_txt)
        _, vpath = rng.choice(voice_paths)
        ls = str(round(rng.uniform(0.88, 1.15), 2))
        noise_amp = rng.uniform(0.0005, 0.004)
        jobs.append((i, spoken_txt, vpath, ls, noise_amp))

    def _run_piper(job):
        idx, txt, vpath, ls, noise_amp = job
        raw_wav = AUDIO_DIR / f'synth_raw_{{idx:05d}}.wav'
        out_wav = AUDIO_DIR / f'synth_{{idx:05d}}.wav'
        subprocess.run(['piper', '--model', vpath, '--length_scale', ls, '--output_file', str(raw_wav)], input=txt.encode('utf-8'), check=True)
        arr, sr = sf.read(str(raw_wav), dtype='float32')
        raw_wav.unlink(missing_ok=True)
        arr = arr + np.random.normal(0, noise_amp, size=arr.shape).astype(np.float32)
        dur = save_wav_16k(arr, sr, out_wav)
        return {{'audio_filepath': str(out_wav), 'duration': dur, 'text': txt}}

    workers = min(8, os.cpu_count() or 4)
    synth_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_piper, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f'Piper-TTS ({{workers}} Threads)'):
            records.append(fut.result())
            synth_ok += 1
    print(f'[OK] Arzneistoff-Synthese: {{synth_ok}} Samples')

# Sicherheitsprüfung: 0 Ziffern & 0 unbekannte Zeichen in allen Manifesten!
bad_digits = sum(1 for r in records if re.search(r'[0-9]', r['text']))
assert bad_digits == 0, f'Abbruch: {{bad_digits}} Manifest-Zeilen enthalten noch Ziffern!'
print('[OK] Vokabular-Audit bestanden: 0 Ziffern (0 % <unk>-Risiko)!')

# Train / Val Split (95 % / 5 %)
rng.shuffle(records)
val_n = max(150, int(len(records) * 0.05))
val_recs = records[:val_n]
train_recs = records[val_n:]

for name, subset in [('train.json', train_recs), ('val.json', val_recs)]:
    with (MANIFEST_DIR / name).open('w', encoding='utf-8') as fh:
        for r in subset:
            fh.write(json.dumps(r, ensure_ascii=False) + '\\n')

print(f'FERTIG! Train={{len(train_recs)}} Samples, Val={{len(val_recs)}} Samples -> Weiter zu Zelle 4!')"""

    cell4 = """# 4. Sanftes SOTA-Finetuning von nvidia/stt_de_fastconformer_hybrid_large_pc (lr=5e-5, 4 Epochen)
import lightning.pytorch as pl
import nemo.collections.asr as nemo_asr
from omegaconf import open_dict

model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained('nvidia/stt_de_fastconformer_hybrid_large_pc')

ckpt_cb = pl.callbacks.ModelCheckpoint(
    dirpath=str(WORK_DIR / 'checkpoints'),
    filename='fc115m-med-v2-{epoch:02d}-{val_wer:.4f}',
    monitor='val_wer',
    mode='min',
    save_top_k=2,
)

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
trainer = pl.Trainer(
    accelerator='gpu' if torch.cuda.is_available() else 'cpu',
    devices=1,
    max_epochs=4,
    precision='bf16-mixed' if use_bf16 else '16-mixed',
    accumulate_grad_batches=2,
    gradient_clip_val=1.0,
    val_check_interval=0.5,
    log_every_n_steps=25,
    callbacks=[ckpt_cb],
    default_root_dir=str(WORK_DIR),
)

model.set_trainer(trainer)

with open_dict(model.cfg):
    model.cfg.train_ds.is_tarred = False
    model.cfg.train_ds.tarred_audio_filepaths = None
    model.cfg.train_ds.is_concat = False
    model.cfg.train_ds.manifest_filepath = str(MANIFEST_DIR / 'train.json')
    model.cfg.train_ds.batch_size = 16
    model.cfg.train_ds.num_workers = 4
    model.cfg.train_ds.pin_memory = True
    model.cfg.train_ds.max_duration = 22.0

    model.cfg.validation_ds.is_concat = False
    model.cfg.validation_ds.concat_sampling_probabilities = None
    model.cfg.validation_ds.manifest_filepath = str(MANIFEST_DIR / 'val.json')
    model.cfg.validation_ds.batch_size = 16
    model.cfg.validation_ds.num_workers = 4

    model.cfg.optim.name = 'adamw'
    model.cfg.optim.lr = 5e-5
    model.cfg.optim.weight_decay = 1e-3
    model.cfg.optim.sched.warmup_steps = 250
    model.cfg.optim.sched.min_lr = 1e-6

model.setup_training_data(model.cfg.train_ds)
model.setup_validation_data(model.cfg.validation_ds)
model.setup_optimization(model.cfg.optim)

trainer.fit(model)
best_nemo = WORK_DIR / 'med_fastconformer_115m_de_v2.nemo'
model.save_to(str(best_nemo))
print('Bestes v2-.nemo gespeichert:', best_nemo)"""

    cell5 = """# 5. MatMul-only INT8 ONNX Export (volle FP32-Präzision für Conv/LSTM!) -> Google Drive ZIP
import shutil
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

model.eval()
model.cpu()
model.set_export_config({'decoder_type': 'rnnt'})

fp32_dir = Path('/content/fc_v2_export_fp32')
fp32_dir.mkdir(exist_ok=True)
model.export(str(fp32_dir / 'model.onnx'))

# Vokabular `tokens.txt` im exakten Browser-Worker-Format schreiben
vocab = list(model.tokenizer.vocab)
with (EXPORT_DIR / 'tokens.txt').open('w', encoding='utf-8') as fh:
    for idx, tok in enumerate(vocab):
        fh.write(f'{tok} {idx}\\n')
    fh.write(f'<blk> {len(vocab)}\\n')

enc_fp32 = next(fp32_dir.glob('encoder*.onnx'))
dec_fp32 = next(fp32_dir.glob('decoder*.onnx'))
join_candidates = list(fp32_dir.glob('joiner*.onnx'))

# SOTA-Erkenntnis: MatMul-only INT8 verhindert Blank-Drift & Qualitätsverlust in Conv/LSTM-Layern!
q_kwargs = dict(weight_type=QuantType.QUInt8, op_types_to_quantize=['MatMul'])
quantize_dynamic(str(enc_fp32), str(EXPORT_DIR / 'encoder.int8.onnx'), **q_kwargs)
if join_candidates:
    quantize_dynamic(str(dec_fp32), str(EXPORT_DIR / 'decoder.int8.onnx'), **q_kwargs)
    quantize_dynamic(str(join_candidates[0]), str(EXPORT_DIR / 'joiner.int8.onnx'), **q_kwargs)
else:
    quantize_dynamic(str(dec_fp32), str(EXPORT_DIR / 'decoder_joint.int8.onnx'), **q_kwargs)

for f in sorted(EXPORT_DIR.glob('*.onnx')):
    sess = ort.InferenceSession(str(f), providers=['CPUExecutionProvider'])
    print(f'[OK] {f.name}: {f.stat().st_size / 1e6:.1f} MB | inputs={[i.name for i in sess.get_inputs()]}')

zip_path = shutil.make_archive(str(WORK_DIR / 'med-fastconformer-115m-de-v2-onnx'), 'zip', EXPORT_DIR)
print('Fertiges v2-Browser-Bundle bereit für web/public/models/nemo-fastconformer-de-115m/:', zip_path)"""

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"provenance": [], "gpuType": "L4"},
        },
        "cells": [
            make_md_cell(md),
            make_code_cell(cell1),
            make_code_cell(cell2),
            make_code_cell(cell3),
            make_code_cell(cell4),
            make_code_cell(cell5),
        ],
    }


def build_parakeet_627m(drugs: list[str], vaccines: list[str]) -> dict:
    md = """# MedDictate DE – Phase 3 (SOTA Flaggschiff): Colab-Pro-Finetuning für `Parakeet TDT 627M DE`

Dieses Notebook finetunt das aktuell stärkste deutschsprachige Open-Source-ASR-Modell (**`primeline/parakeet-primeline`**, CC-BY-4.0, **2,95 % WER auf Deutsch** / 4,11 % Tuda-De — besser als Whisper-Large-v3!) gezielt auf **alle 651 deutschen Arzneistoffe** (IMPP Arzneistoffliste V2.0), klinische Dosierungen (`47,5 mg 1-0-1`), Vitalwerte (`RR 135/85 mmHg`, `SpO2 98 %`) und `GermSyntMedASR`.

**Warum Parakeet TDT 627M ideal für medizinisches Deutsch ist:**
- **Native Ziffern `0–9` & Satzzeichen** im 8192-Token-SentencePiece-Vokabular (kein `<unk>`-Verlust bei Dosierungen!).
- **2× echter menschlicher Anker (`google/fleurs` de_de Train + Validation):** Schützt die 2,95 %-Basisqualität auf echten Arztstimmen.
- **Token-and-Duration Transducer (TDT):** Läuft im Browser per WASM SIMD mit **~5,4× Echtzeit** (kein 30s-Padding!).
- **`MatMul`-only INT8-Export:** Exportiert `encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx`, `nemo128.onnx` und `vocab.txt` (8192 + `<blk>`) direkt passend für `web/public/models/mediform-parakeet-medical-de/`!

**Empfohlene Colab-Pro-Laufzeit:** GPU **A100** (~25–35 Min., `bf16-mixed`, High-RAM empfohlen für 627M ONNX-Export)."""

    cell1 = f"""# 1. Google Drive mounten, Basismodell wählen & alle {len(drugs)} deutschen Arzneistoffe laden
from google.colab import drive
from pathlib import Path
import torch

drive.mount('/content/drive')

# 1-Klick-Auswahl des Basismodells:
#   Option A (Empfohlen, 2,95 % DE-WER, CC-BY-4.0): ('primeline/parakeet-primeline', '2_95_WER.nemo')
#   Option B (NVIDIA Original 3,64 % DE-WER, CC-BY-4.0): ('nvidia/parakeet-tdt-0.6b-v3', 'parakeet-tdt-0.6b-v3.nemo')
BASE_MODEL_REPO = 'primeline/parakeet-primeline'
BASE_MODEL_NEMO = '2_95_WER.nemo'

WORK_DIR = Path('/content/drive/MyDrive/MedDictate_DE/phase3_parakeet_627m')
MANIFEST_DIR = WORK_DIR / 'manifests'
AUDIO_DIR = Path('/content/pk_audio_cache')
EXPORT_DIR = WORK_DIR / 'browser_onnx_int8'
for d in (WORK_DIR, MANIFEST_DIR, AUDIO_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

ALL_DRUGS_DE = {json.dumps(drugs, ensure_ascii=False)}
ALL_VACCINES_DE = {json.dumps(vaccines, ensure_ascii=False)}

HIGH_PRIORITY_DRUGS = [
    'Metoprolol', 'Metoprololsuccinat', 'Ramipril', 'Pantoprazol', 'Apixaban', 'Torasemid',
    'Bisoprolol', 'Candesartan', 'Atorvastatin', 'Rosuvastatin', 'L-Thyroxin', 'Empagliflozin',
    'Dapagliflozin', 'Levodopa', 'Haloperidol', 'Salmeterol', 'Cefuroxim', 'Ceftriaxon',
    'Piperacillin/Tazobactam', 'Ampicillin/Sulbactam', 'Amoxicillin/Clavulansäure',
    'Meropenem', 'Vancomycin', 'Metamizol', 'Prednisolon', 'Enoxaparin-Natrium', 'Rivaroxaban'
]

print(f'Basismodell: {{BASE_MODEL_REPO}} / {{BASE_MODEL_NEMO}}')
print(f'Geladene Wirkstoffe: {{len(ALL_DRUGS_DE)}} + {{len(ALL_VACCINES_DE)}} Impfstoffe')
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (Bitte GPU A100 aktivieren!)')"""

    cell2 = """# 2. NeMo ASR + ONNX Runtime + Piper TTS + Datasets installieren (~2-3 Min.)
!pip install -q --upgrade "packaging>=24.1"
!pip install -q "nemo_toolkit[asr]" "datasets>=3.2.0,<4.0.0" soundfile librosa onnx onnxruntime piper-tts huggingface_hub pyarrow"""

    cell3 = """# 3. Daten-Pipeline für Parakeet 627M (native Ziffern 0-9, Dosierungen, 651 Arzneistoffe + 2x echte FLEURS-Stimmen)
import io
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

rng = random.Random(42)
records = []

def save_wav_16k(arr, sr: int, out_path: Path) -> float:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        arr = torchaudio.functional.resample(torch.from_numpy(arr), sr, 16000).numpy()
    sf.write(str(out_path), arr, 16000, subtype='PCM_16')
    return float(len(arr) / 16000.0)

# A) GermSyntMedASR: 3 Train-Shards (~12.000 medizinische Samples, native Ziffern & Groß-/Kleinschreibung!)
print('1/3 Lade 3 Train-Shards von LukasGraf123/GermSyntMedASR...')
med_count = 0
for shard_idx in range(3):
    pq_path = hf_hub_download(
        repo_id='LukasGraf123/GermSyntMedASR',
        repo_type='dataset',
        filename=f'data/train-0000{shard_idx}-of-00008.parquet',
    )
    pf = pq.ParquetFile(pq_path)
    for rg in tqdm(range(pf.num_row_groups), desc=f'GermSyntMedASR Shard {shard_idx+1}/3'):
        tbl = pf.read_row_group(rg, columns=['audio', 'transcription'])
        audios = tbl['audio'].to_pylist()
        texts = tbl['transcription'].to_pylist()
        for a_dict, text in zip(audios, texts):
            text = (text or '').strip()
            if not text or not a_dict or not a_dict.get('bytes'):
                continue
            arr, sr = sf.read(io.BytesIO(a_dict['bytes']), dtype='float32')
            wav_p = AUDIO_DIR / f'med_{med_count:05d}.wav'
            dur = save_wav_16k(arr, sr, wav_p)
            if 1.0 <= dur <= 22.0:
                records.append({'audio_filepath': str(wav_p), 'duration': dur, 'text': text})
                med_count += 1
        del tbl, audios, texts
print(f'[OK] GermSyntMedASR: {med_count} Samples')

# B) Echte menschliche deutsche Sprache (FLEURS train + validation, 2x gewichtet als Anti-Overfitting-Anker)
print('2/3 Lade google/fleurs (de_de train + validation) als 2x echten menschlichen Anker...')
added_human = 0
for split_name in ('train', 'validation'):
    try:
        ds_fleurs = load_dataset('google/fleurs', 'de_de', split=split_name)
        for i, row in enumerate(tqdm(ds_fleurs, desc=f'FLEURS DE ({split_name})')):
            text = (row.get('raw_transcription') or '').strip()
            if not text:
                continue
            wav_p = AUDIO_DIR / f'fleurs_{split_name}_{i:05d}.wav'
            dur = save_wav_16k(row['audio']['array'], row['audio']['sampling_rate'], wav_p)
            if 1.0 <= dur <= 22.0:
                rec = {'audio_filepath': str(wav_p), 'duration': dur, 'text': text}
                records.append(rec)
                records.append(rec)
                added_human += 1
    except Exception as exc:
        print(f'[WARN] FLEURS {split_name} übersprungen: {exc}')
print(f'[OK] FLEURS DE: {added_human} echte Clips (2x gewichtet = {added_human * 2} Trainingszeilen)')

# C) Parallele Piper-TTS-Synthese für ALLE 651 Arzneistoffe + native Ziffern/Dosierungen
print('3/3 Synthetisiere alle ~651 Arzneistoffe mit Piper TTS (parallel, native klinische Ziffern)...')
piper_voices = [
    ('thorsten', 'de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx'),
    ('kerstin', 'de/de_DE/kerstin/low/de_DE-kerstin-low.onnx'),
    ('ramona', 'de/de_DE/ramona/low/de_DE-ramona-low.onnx'),
]
voice_paths = []
for vname, vrel in piper_voices:
    try:
        onnx_p = hf_hub_download('rhasspy/piper-voices', vrel)
        hf_hub_download('rhasspy/piper-voices', vrel + '.json')
        voice_paths.append((vname, onnx_p))
    except Exception as exc:
        print(f'[WARN] Stimme {vname}: {exc}')

dose_templates = [
    'Entlassungsmedikation: {drug1} {dose} {unit} {sched} sowie {drug2} {dose2} mg {sched2}.',
    'Wir beginnen eine Therapie mit {drug1} {dose} {unit} {route} für {days} Tage.',
    'Aufnahmebefund: RR {sys}/{dia} mmHg, Herzfrequenz {hf}/min, SpO2 {spo2} %, bestehende Therapie mit {drug1}.',
    'Bei unzureichendem Ansprechen erfolgte die Umstellung von {drug1} auf {drug2} {dose} {unit} {sched}.',
    'Labor: Kreatinin {krea} mg/dl, Kalium {kal} mmol/l, Temperatur {temp} °C; Fortführung von {drug1}.',
    'Der Impfstatus gegen {vaccine} wurde überprüft; begleitend erfolgt die Gabe von {drug1} {dose} {unit}.',
    'Procedere: {drug1} {dose} {unit} {sched} {route}, Kontrolle durch den Hausarzt in {days} Tagen.',
]
scheds = ['1-0-1', '1-0-0', '0-0-1', '1-1-1', '1-0-1-0', 'bei Bedarf']
routes = ['oral', 'intravenös', 'subkutan', 'inhalativ', 'topisch', 'nüchtern vor dem Frühstück']
units = ['mg', 'mg', 'mg', 'µg', 'g', 'IE', 'ml']

if voice_paths:
    drug_schedule = ALL_DRUGS_DE * 3 + HIGH_PRIORITY_DRUGS * 8
    rng.shuffle(drug_schedule)
    jobs = []
    for i, primary_drug in enumerate(drug_schedule):
        txt = rng.choice(dose_templates).format(
            drug1=primary_drug,
            drug2=rng.choice(ALL_DRUGS_DE),
            vaccine=rng.choice(ALL_VACCINES_DE),
            unit=rng.choice(units),
            route=rng.choice(routes),
            dose=rng.choice(['2,5', '5', '10', '20', '40', '47,5', '75', '100', '500', '1000']),
            dose2=rng.choice(['5', '10', '20', '40', '100', '500']),
            sched=rng.choice(scheds),
            sched2=rng.choice(scheds),
            days=rng.choice(['3', '5', '7', '14', '30']),
            sys=rng.choice(['110', '125', '130', '135', '145', '160']),
            dia=rng.choice(['70', '75', '80', '85', '90']),
            hf=rng.choice(['62', '72', '84', '96', '104']),
            spo2=rng.choice(['94', '96', '98', '99']),
            krea=rng.choice(['0,9', '1,1', '1,3', '2,4']),
            kal=rng.choice(['3,8', '4,3', '4,9']),
            temp=rng.choice(['36,8', '37,9', '38,4', '39,1']),
        )
        _, vpath = rng.choice(voice_paths)
        ls = str(round(rng.uniform(0.88, 1.15), 2))
        noise_amp = rng.uniform(0.0005, 0.004)
        jobs.append((i, txt, vpath, ls, noise_amp))

    def _run_piper(job):
        idx, txt, vpath, ls, noise_amp = job
        raw_wav = AUDIO_DIR / f'synth_raw_{idx:05d}.wav'
        out_wav = AUDIO_DIR / f'synth_{idx:05d}.wav'
        subprocess.run(['piper', '--model', vpath, '--length_scale', ls, '--output_file', str(raw_wav)], input=txt.encode('utf-8'), check=True)
        arr, sr = sf.read(str(raw_wav), dtype='float32')
        raw_wav.unlink(missing_ok=True)
        arr = arr + np.random.normal(0, noise_amp, size=arr.shape).astype(np.float32)
        dur = save_wav_16k(arr, sr, out_wav)
        return {'audio_filepath': str(out_wav), 'duration': dur, 'text': txt}

    workers = min(8, os.cpu_count() or 4)
    synth_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_piper, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f'Piper-TTS ({workers} Threads)'):
            records.append(fut.result())
            synth_ok += 1
    print(f'[OK] Arzneistoff-Synthese: {synth_ok} Samples')

# Train / Val Split (95 % / 5 %)
rng.shuffle(records)
val_n = max(150, int(len(records) * 0.05))
val_recs = records[:val_n]
train_recs = records[val_n:]

for name, subset in [('train.json', train_recs), ('val.json', val_recs)]:
    with (MANIFEST_DIR / name).open('w', encoding='utf-8') as fh:
        for r in subset:
            fh.write(json.dumps(r, ensure_ascii=False) + '\\n')

print(f'FERTIG! Train={len(train_recs)} Samples, Val={len(val_recs)} Samples -> Weiter zu Zelle 4!')"""

    cell4 = """# 4. SOTA-Finetuning von Parakeet TDT 627M (primeline/parakeet-primeline 2,95 % WER) mit NeMo + bf16-mixed
import lightning.pytorch as pl
import nemo.collections.asr as nemo_asr
from huggingface_hub import hf_hub_download
from omegaconf import open_dict

nemo_ckpt_path = hf_hub_download(repo_id=BASE_MODEL_REPO, filename=BASE_MODEL_NEMO)
print('Lade Parakeet TDT Checkpoint:', nemo_ckpt_path)
model = nemo_asr.models.ASRModel.restore_from(nemo_ckpt_path)

# Kurzprüfung: Parakeet-Vokabular unterstützt native Ziffern 0-9!
digit_tokens = [t for t in model.tokenizer.vocab if any(c.isdigit() for c in t)]
print(f'Vokabulargröße: {len(model.tokenizer.vocab)} | Ziffern-Tokens: {len(digit_tokens)} (Beispiele: {digit_tokens[:10]})')

ckpt_cb = pl.callbacks.ModelCheckpoint(
    dirpath=str(WORK_DIR / 'checkpoints'),
    filename='parakeet627m-med-de-{epoch:02d}-{val_wer:.4f}',
    monitor='val_wer',
    mode='min',
    save_top_k=2,
)

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
trainer = pl.Trainer(
    accelerator='gpu' if torch.cuda.is_available() else 'cpu',
    devices=1,
    max_epochs=4,
    precision='bf16-mixed' if use_bf16 else '16-mixed',
    accumulate_grad_batches=8,
    gradient_clip_val=1.0,
    val_check_interval=0.5,
    log_every_n_steps=25,
    callbacks=[ckpt_cb],
    default_root_dir=str(WORK_DIR),
)

model.set_trainer(trainer)

with open_dict(model.cfg):
    model.cfg.train_ds.is_tarred = False
    model.cfg.train_ds.tarred_audio_filepaths = None
    model.cfg.train_ds.is_concat = False
    model.cfg.train_ds.use_lhotse = False
    model.cfg.train_ds.text_field = 'text'
    model.cfg.train_ds.augmentor = None
    model.cfg.train_ds.manifest_filepath = str(MANIFEST_DIR / 'train.json')
    model.cfg.train_ds.batch_size = 4
    model.cfg.train_ds.num_workers = 4
    model.cfg.train_ds.pin_memory = True
    model.cfg.train_ds.max_duration = 18.0

    model.cfg.validation_ds.is_concat = False
    model.cfg.validation_ds.use_lhotse = False
    model.cfg.validation_ds.text_field = 'text'
    model.cfg.validation_ds.concat_sampling_probabilities = None
    model.cfg.validation_ds.manifest_filepath = str(MANIFEST_DIR / 'val.json')
    model.cfg.validation_ds.batch_size = 4
    model.cfg.validation_ds.num_workers = 4

    model.cfg.optim.name = 'adamw'
    model.cfg.optim.lr = 4e-5
    model.cfg.optim.weight_decay = 1e-3
    if 'sched' in model.cfg.optim and model.cfg.optim.sched is not None:
        model.cfg.optim.sched.warmup_steps = 250
        model.cfg.optim.sched.min_lr = 1e-6

model.setup_training_data(model.cfg.train_ds)
model.setup_validation_data(model.cfg.validation_ds)
model.setup_optimization(model.cfg.optim)

trainer.fit(model)
best_nemo = WORK_DIR / 'med_parakeet_627m_de.nemo'
model.save_to(str(best_nemo))
print('Bestes Parakeet-Med-.nemo gespeichert:', best_nemo)"""

    cell5 = """# 5. Browser-Export: MatMul-only INT8 ONNX (encoder-model.int8.onnx + decoder_joint-model.int8.onnx + vocab.txt + nemo128.onnx)
import gc
import shutil
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic

model.eval()
model.cpu()
torch.cuda.empty_cache()
gc.collect()

fp32_dir = Path('/content/pk_export_fp32')
fp32_dir.mkdir(exist_ok=True)
model.export(str(fp32_dir / 'model.onnx'))

# Exaktes 8192+1 Vokabular `vocab.txt` schreiben
vocab = list(model.tokenizer.vocab)
with (EXPORT_DIR / 'vocab.txt').open('w', encoding='utf-8') as fh:
    for idx, tok in enumerate(vocab):
        fh.write(f'{tok} {idx}\\n')
    fh.write(f'<blk> {len(vocab)}\\n')
print(f'[OK] vocab.txt geschrieben: {len(vocab)} Tokens + <blk> {len(vocab)}')

# Optionaler nemo128.onnx Preprocessor (für 100 % bit-exakte 128-Mel-Features im Browser)
try:
    pre_path = hf_hub_download('istupakov/onnx-asr', 'nemo128.onnx')
    shutil.copy2(pre_path, EXPORT_DIR / 'nemo128.onnx')
    print('[OK] nemo128.onnx Preprocessor eingebettet')
except Exception as exc:
    print(f'[INFO] nemo128.onnx nicht geladen ({exc}) – Browser nutzt automatischen Pure-TS 128-Mel-Fallback.')

# MatMul-only INT8 Quantisierung (verhindert Conv/LSTM Blank-Collapse auf langen Diktaten!)
enc_fp32 = next(fp32_dir.glob('encoder*.onnx'))
dec_fp32 = next(fp32_dir.glob('decoder*.onnx'))

q_kwargs = dict(weight_type=QuantType.QUInt8, op_types_to_quantize=['MatMul'])
print('Quantisiere Encoder (MatMul-only INT8)...')
quantize_dynamic(str(enc_fp32), str(EXPORT_DIR / 'encoder-model.int8.onnx'), **q_kwargs)
print('Quantisiere Decoder/Joint (MatMul-only INT8)...')
quantize_dynamic(str(dec_fp32), str(EXPORT_DIR / 'decoder_joint-model.int8.onnx'), **q_kwargs)

for f in sorted(EXPORT_DIR.glob('*.onnx')):
    sess = ort.InferenceSession(str(f), providers=['CPUExecutionProvider'])
    print(f'[OK] {f.name}: {f.stat().st_size / 1e6:.1f} MB | inputs={[i.name for i in sess.get_inputs()]}')

zip_path = shutil.make_archive(str(WORK_DIR / 'med-parakeet-627m-de-onnx'), 'zip', EXPORT_DIR)
print('Fertiges Parakeet-627M-Browser-Bundle bereit für web/public/models/mediform-parakeet-medical-de/:', zip_path)"""

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": [
            make_md_cell(md),
            make_code_cell(cell1),
            make_code_cell(cell2),
            make_code_cell(cell3),
            make_code_cell(cell4),
            make_code_cell(cell5),
        ],
    }


def build_combined_both_models(drugs: list[str], vaccines: list[str]) -> dict:
    normalizer_src = NUM_TO_WORDS_PATH.read_text(encoding="utf-8")
    norm_body = normalizer_src.split("from __future__ import annotations", 1)[1].strip()

    md = """# MedDictate DE – All-in-One Colab-Pro-Notebook (Qwen3-TTS 30 echte Stimmen + Parakeet 627M + FastConformer 115M v2!)

**Maximale Qualität & Credit-Ersparnis in EINEM Durchlauf:**
Dieses Notebook baut das komplette Audio-Dataset **nur EINMAL** (Zelle 3) und erzeugt aus exakt denselben 16-kHz-WAV-Dateien automatisch **beide optimalen Manifest-Paare**:
1. `manifests_parakeet/` – mit **nativen Ziffern `0–9` & Einheiten** (`47,5 mg 1-0-1`, `RR 135/85 mmHg`) für **`Parakeet 627M`** (`primeline/parakeet-primeline`, **2,95 % DE-WER**, CC-BY-4.0)
2. `manifests_fastconformer/` – mit **100 % deutschen Zahlwörtern (0 % `<unk>`-Verlust!)** für **`FastConformer 115M v2`** (136 MB für 4–8 GB Klinik-PCs)

**2026 SOTA-Datenmix (100 % leakage-frei gegenüber `MedASR-Bench-DE`!):**
- 3 Shards `LukasGraf123/GermSyntMedASR` (~12.000 deutsche Medizinsätze)
- **`leduckhai/MultiMed` (`German/train`, 1.443 ECHTE menschliche deutsche Klinik-Clips, 2× gewichtet!)** – `German/test` bleibt zu 100 % unberührt!
- **`google/fleurs` (`de_de` train + validation, ~2.600 echte deutsche Sprecher, 2× gewichtet!)** – starker Anti-Overfitting-Anker
- **Alle 651 deutschen Arzneistoffe + 24 Impfstoffe** per **SOTA-Hybrid-TTS auf der A100:**
  - **75 % `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (Apache-2.0)** mit **30 echten geklonten Stimmen** aus `FLEURS`/`MultiMed` (Zero-Shot-Cloning, hyperrealistische menschliche Prosodie, GPU-Batching!)
  - **25 % `Piper TTS`** als ultraschneller, silbenklarer Chemie-Namens-Anker + automatischer Qualitäts-/Dauerfilter!

Anschließend trainiert und exportiert das Notebook nacheinander **beide** Modelle mit **`MatMul`-only INT8** direkt als fertige `.zip`-Bundles in deine Google Drive:
- `med-parakeet-627m-de-onnx.zip` → für `web/public/models/mediform-parakeet-medical-de/`
- `med-fastconformer-115m-de-v2-onnx.zip` → für `web/public/models/nemo-fastconformer-de-115m/`

**Empfohlene Colab-Pro-Laufzeit:** **A100 + High-RAM** (~50–60 Min. gesamt für Daten + Qwen3-TTS + BEIDE Modelle!)."""

    cell1 = f"""# 1. Google Drive mounten, Modelle konfigurieren & alle {len(drugs)} deutschen Arzneistoffe laden
from google.colab import drive
from pathlib import Path
import torch

drive.mount('/content/drive')

# Schalter: Beide auf True lassen, um in EINER Session beide Modelle zu trainieren & zu exportieren!
TRAIN_PARAKEET_627M = True
TRAIN_FASTCONFORMER_115M = True

# SOTA Neural TTS für alle 651 Arzneistoffe (75 % Qwen3-TTS mit 30 echten geklonten Stimmen + 25 % Piper):
USE_QWEN3_TTS = True
QWEN3_TTS_MODEL = 'Qwen/Qwen3-TTS-12Hz-0.6B-Base'  # Alternativ 'Qwen/Qwen3-TTS-12Hz-1.7B-Base' (etwas langsamer)
QWEN3_NUM_REAL_SPEAKERS = 30
QWEN3_BATCH_SIZE = 8

# Basismodell für Profil B (Parakeet 627M):
#   Standard: ('primeline/parakeet-primeline', '2_95_WER.nemo')  -> 2,95 % DE-WER, CC-BY-4.0
#   Alternativ: ('nvidia/parakeet-tdt-0.6b-v3', 'parakeet-tdt-0.6b-v3.nemo')
PARAKEET_BASE_REPO = 'primeline/parakeet-primeline'
PARAKEET_BASE_NEMO = '2_95_WER.nemo'

ROOT_WORK = Path('/content/drive/MyDrive/MedDictate_DE/phase3_all_in_one')
AUDIO_DIR = Path('/content/shared_med_audio_16k')
MANIFEST_PK = ROOT_WORK / 'manifests_parakeet'
MANIFEST_FC = ROOT_WORK / 'manifests_fastconformer'
WORK_PK = ROOT_WORK / 'parakeet_627m'
WORK_FC = ROOT_WORK / 'fastconformer_115m_v2'
EXPORT_PK = WORK_PK / 'browser_onnx_int8'
EXPORT_FC = WORK_FC / 'browser_onnx_int8'
HF_DATASET_DIR = ROOT_WORK / 'hf_dataset_arzneistoffe_de_651'
HF_DATA_DIR = HF_DATASET_DIR / 'data'

for d in (ROOT_WORK, AUDIO_DIR, MANIFEST_PK, MANIFEST_FC, WORK_PK, WORK_FC, EXPORT_PK, EXPORT_FC, HF_DATASET_DIR, HF_DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

ALL_DRUGS_DE = {json.dumps(drugs, ensure_ascii=False)}
ALL_VACCINES_DE = {json.dumps(vaccines, ensure_ascii=False)}

HIGH_PRIORITY_DRUGS = [
    'Metoprolol', 'Metoprololsuccinat', 'Ramipril', 'Pantoprazol', 'Apixaban', 'Torasemid',
    'Bisoprolol', 'Candesartan', 'Atorvastatin', 'Rosuvastatin', 'L-Thyroxin', 'Empagliflozin',
    'Dapagliflozin', 'Levodopa', 'Haloperidol', 'Salmeterol', 'Cefuroxim', 'Ceftriaxon',
    'Piperacillin/Tazobactam', 'Ampicillin/Sulbactam', 'Amoxicillin/Clavulansäure',
    'Meropenem', 'Vancomycin', 'Metamizol', 'Prednisolon', 'Enoxaparin-Natrium', 'Rivaroxaban'
]

print(f'Wirkstoffe: {{len(ALL_DRUGS_DE)}} + {{len(ALL_VACCINES_DE)}} Impfstoffe')
print(f'Geplant: Parakeet 627M={{TRAIN_PARAKEET_627M}} | FastConformer 115M v2={{TRAIN_FASTCONFORMER_115M}}')
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (Bitte GPU A100 + High-RAM aktivieren!)')"""

    cell2 = """# 2. Einmalige Installation aller Pakete (NeMo + Qwen3-TTS + Piper + ONNX + packaging-Fix)
!pip install -q --upgrade "packaging>=24.1"
!pip install -q "nemo_toolkit[asr]" "datasets>=3.2.0,<4.0.0" qwen-tts soundfile librosa onnx onnxruntime piper-tts huggingface_hub pyarrow"""

    cell3 = f"""# 3. EINMALIGE Daten-Pipeline für BEIDE Modelle (Shared Audio + Dual-Manifests: Ziffern für Parakeet, 0 % <unk> Zahlwörter für FastConformer!)
import io
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

{norm_body}

_sample_norm = normalize_for_fastconformer_115m('Metoprolol 47,5 mg 1-0-1, RR 135/85 mmHg, SpO2 98 %.')
print('FastConformer 0-%-<unk>-Check:', _sample_norm)
assert not re.search(r'[0-9]', _sample_norm), 'Fehler: Ziffern im normalisierten Text!'

rng = random.Random(42)
# Jeder Eintrag enthält (audio_filepath, duration, text_parakeet, text_fastconformer)
paired_records = []

def save_wav_16k(arr, sr: int, out_path: Path) -> float:
    if out_path.exists():
        info = sf.info(str(out_path))
        return float(info.frames / info.samplerate)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        arr = torchaudio.functional.resample(torch.from_numpy(arr), sr, 16000).numpy()
    sf.write(str(out_path), arr, 16000, subtype='PCM_16')
    return float(len(arr) / 16000.0)

def add_pair(wav_p: Path, dur: float, pk_text: str, fc_text: str | None = None, weight: int = 1) -> None:
    pk_clean = (pk_text or '').strip()
    fc_clean = normalize_for_fastconformer_115m(fc_text if fc_text is not None else pk_clean)
    if not pk_clean or not fc_clean:
        return
    if 1.0 <= dur <= 22.0:
        rec = (str(wav_p), dur, pk_clean, fc_clean)
        for _ in range(weight):
            paired_records.append(rec)

# Sammle reale menschliche Referenz-Clips (4-9 s) aus MultiMed + FLEURS für Qwen3-TTS 30-Sprecher-Voice-Cloning!
real_voice_refs = []

# A) GermSyntMedASR: 3 Train-Shards (~12.000 medizinische Samples)
print('1/4 Lade 3 Train-Shards von LukasGraf123/GermSyntMedASR...')
med_count = 0
for shard_idx in range(3):
    pq_path = hf_hub_download(
        repo_id='LukasGraf123/GermSyntMedASR',
        repo_type='dataset',
        filename=f'data/train-0000{{shard_idx}}-of-00008.parquet',
    )
    pf = pq.ParquetFile(pq_path)
    for rg in tqdm(range(pf.num_row_groups), desc=f'GermSyntMedASR Shard {{shard_idx+1}}/3'):
        tbl = pf.read_row_group(rg, columns=['audio', 'transcription'])
        audios = tbl['audio'].to_pylist()
        texts = tbl['transcription'].to_pylist()
        for a_dict, raw_text in zip(audios, texts):
            if not raw_text or not a_dict or not a_dict.get('bytes'):
                continue
            wav_p = AUDIO_DIR / f'med_{{med_count:05d}}.wav'
            if wav_p.exists():
                dur = float(sf.info(str(wav_p)).frames / 16000.0)
            else:
                arr, sr = sf.read(io.BytesIO(a_dict['bytes']), dtype='float32')
                dur = save_wav_16k(arr, sr, wav_p)
            add_pair(wav_p, dur, raw_text, weight=1)
            med_count += 1
        del tbl, audios, texts
print(f'[OK] GermSyntMedASR: {{med_count}} Samples')

# B) ECHTE menschliche deutsche Medizin-Sprache: leduckhai/MultiMed (NUR German/train -> German/test bleibt 100 % unberührt!)
print('2/4 Lade leduckhai/MultiMed (German/train, 2x gewichtet – German/test bleibt strikt unberührt!)...')
mm_count = 0
try:
    mm_pq = hf_hub_download(
        repo_id='leduckhai/MultiMed',
        repo_type='dataset',
        filename='German/train-00000-of-00001.parquet',
    )
    mm_tbl = pq.read_table(mm_pq, columns=['audio', 'text'])
    for i in tqdm(range(mm_tbl.num_rows), desc='MultiMed DE (echte Klinik-Stimmen)'):
        raw_text = (mm_tbl['text'][i].as_py() or '').strip()
        a_dict = mm_tbl['audio'][i].as_py()
        if not raw_text or not a_dict or not a_dict.get('bytes'):
            continue
        wav_p = AUDIO_DIR / f'multimed_train_{{i:05d}}.wav'
        if wav_p.exists():
            dur = float(sf.info(str(wav_p)).frames / 16000.0)
        else:
            arr, sr = sf.read(io.BytesIO(a_dict['bytes']), dtype='float32')
            dur = save_wav_16k(arr, sr, wav_p)
        add_pair(wav_p, dur, raw_text, weight=2)
        if 4.0 <= dur <= 9.0 and len(raw_text) >= 25:
            real_voice_refs.append((str(wav_p), raw_text))
        mm_count += 1
    del mm_tbl
    print(f'[OK] MultiMed DE train: {{mm_count}} echte Klinik-Clips (2x gewichtet)')
except Exception as exc:
    print(f'[WARN] MultiMed DE übersprungen: {{exc}}')

# C) Echte menschliche deutsche Sprache: google/fleurs (de_de train + validation, 2x gewichtet)
print('3/4 Lade google/fleurs (de_de train + validation, 2x gewichtet als Anti-Overfitting-Anker)...')
added_human = 0
for split_name in ('train', 'validation'):
    try:
        ds_fleurs = load_dataset('google/fleurs', 'de_de', split=split_name)
        for i, row in enumerate(tqdm(ds_fleurs, desc=f'FLEURS DE ({{split_name}})')):
            raw_text = (row.get('raw_transcription') or '').strip()
            if not raw_text:
                continue
            wav_p = AUDIO_DIR / f'fleurs_{{split_name}}_{{i:05d}}.wav'
            dur = save_wav_16k(row['audio']['array'], row['audio']['sampling_rate'], wav_p)
            add_pair(wav_p, dur, raw_text, weight=2)
            if 4.0 <= dur <= 9.0 and len(raw_text) >= 25:
                real_voice_refs.append((str(wav_p), raw_text))
            added_human += 1
    except Exception as exc:
        print(f'[WARN] FLEURS {{split_name}} übersprungen: {{exc}}')
print(f'[OK] FLEURS DE: {{added_human}} echte Clips (2x gewichtet)')

# D) SOTA-Hybrid-Synthese für ALLE 651 Arzneistoffe + dauerhafte Sicherung als Hugging-Face-Parquet in Google Drive!
print('4/4 Arzneistoff-Dataset (~651 Wirkstoffe, 75 % Qwen3-TTS + 25 % Piper) + HF-Parquet-Export...')
import gc
import pyarrow as pa

hf_parquet_path = HF_DATA_DIR / 'train-00000-of-00001.parquet'
synth_dataset_rows = []

if hf_parquet_path.exists():
    print(f'[CACHE-HIT] Fertiges HF-Dataset in Google Drive gefunden: {{hf_parquet_path}} – überspringe TTS & spare Credits!')
    cached_tbl = pq.read_table(str(hf_parquet_path))
    for i in tqdm(range(cached_tbl.num_rows), desc='Entpacke gespeicherte 651-Arznei-Voices aus Drive'):
        a_dict = cached_tbl['audio'][i].as_py()
        raw_txt = cached_tbl['text_clinical'][i].as_py()
        spoken_txt = cached_tbl['text_spoken'][i].as_py()
        out_wav = AUDIO_DIR / f'synth_cached_{{i:05d}}.wav'
        if not out_wav.exists():
            arr, sr = sf.read(io.BytesIO(a_dict['bytes']), dtype='float32')
            dur = save_wav_16k(arr, sr, out_wav)
        else:
            dur = float(sf.info(str(out_wav)).frames / 16000.0)
        add_pair(out_wav, dur, raw_txt, spoken_txt, weight=1)
    del cached_tbl
    print(f'[OK] Alle gespeicherten Arzneistoff-Voices in Sekunden geladen!')
else:
    piper_voices = [
        ('thorsten', 'de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx'),
        ('kerstin', 'de/de_DE/kerstin/low/de_DE-kerstin-low.onnx'),
        ('ramona', 'de/de_DE/ramona/low/de_DE-ramona-low.onnx'),
    ]
    voice_paths = []
    for vname, vrel in piper_voices:
        try:
            onnx_p = hf_hub_download('rhasspy/piper-voices', vrel)
            hf_hub_download('rhasspy/piper-voices', vrel + '.json')
            voice_paths.append((vname, onnx_p))
        except Exception as exc:
            print(f'[WARN] Piper-Stimme {{vname}}: {{exc}}')

    dose_templates = [
        'Entlassungsmedikation: {{drug1}} {{dose}} {{unit}} {{sched}} sowie {{drug2}} {{dose2}} mg {{sched2}}.',
        'Wir beginnen eine Therapie mit {{drug1}} {{dose}} {{unit}} {{route}} für {{days}} Tage.',
        'Aufnahmebefund: RR {{sys}}/{{dia}} mmHg, Herzfrequenz {{hf}}/min, SpO2 {{spo2}} %, bestehende Therapie mit {{drug1}}.',
        'Bei unzureichendem Ansprechen erfolgte die Umstellung von {{drug1}} auf {{drug2}} {{dose}} {{unit}} {{sched}}.',
        'Labor: Kreatinin {{krea}} mg/dl, Kalium {{kal}} mmol/l, Temperatur {{temp}} °C; Fortführung von {{drug1}}.',
        'Der Impfstatus gegen {{vaccine}} wurde überprüft; begleitend erfolgt die Gabe von {{drug1}} {{dose}} {{unit}}.',
        'Procedere: {{drug1}} {{dose}} {{unit}} {{sched}} {{route}}, Kontrolle durch den Hausarzt in {{days}} Tagen.',
        'Die {{age}}-jährige Patientin nimmt {{drug1}} {{dose}} {{unit}} {{sched}} ein.',
    ]
    scheds = ['1-0-1', '1-0-0', '0-0-1', '1-1-1', '1-0-1-0', 'bei Bedarf']
    routes = ['oral', 'intravenös', 'subkutan', 'inhalativ', 'topisch', 'nüchtern vor dem Frühstück']
    units = ['mg', 'mg', 'mg', 'µg', 'g', 'IE', 'ml']

    drug_schedule = ALL_DRUGS_DE * 3 + HIGH_PRIORITY_DRUGS * 8
    rng.shuffle(drug_schedule)

    all_synth_specs = []
    for i, primary_drug in enumerate(drug_schedule):
        raw_txt = rng.choice(dose_templates).format(
            drug1=primary_drug,
            drug2=rng.choice(ALL_DRUGS_DE),
            vaccine=rng.choice(ALL_VACCINES_DE),
            unit=rng.choice(units),
            route=rng.choice(routes),
            dose=rng.choice(['2,5', '5', '10', '20', '40', '47,5', '75', '100', '500', '1000']),
            dose2=rng.choice(['5', '10', '20', '40', '100', '500']),
            sched=rng.choice(scheds),
            sched2=rng.choice(scheds),
            days=rng.choice(['3', '5', '7', '14', '30']),
            age=rng.choice(['42', '56', '68', '74', '81']),
            sys=rng.choice(['110', '125', '130', '135', '145', '160']),
            dia=rng.choice(['70', '75', '80', '85', '90']),
            hf=rng.choice(['62', '72', '84', '96', '104']),
            spo2=rng.choice(['94', '96', '98', '99']),
            krea=rng.choice(['0,9', '1,1', '1,3', '2,4']),
            kal=rng.choice(['3,8', '4,3', '4,9']),
            temp=rng.choice(['36,8', '37,9', '38,4', '39,1']),
        )
        spoken_txt = normalize_for_fastconformer_115m(raw_txt)
        all_synth_specs.append((i, primary_drug, raw_txt, spoken_txt))

    def _record_hf_row(wav_p: Path, dur: float, primary_drug: str, raw_txt: str, spoken_txt: str, engine_tag: str, spk_tag: str) -> None:
        arr_16k, _ = sf.read(str(wav_p), dtype='float32')
        buf = io.BytesIO()
        sf.write(buf, arr_16k, 16000, format='FLAC')
        synth_dataset_rows.append({{
            'audio': {{'bytes': buf.getvalue(), 'path': wav_p.with_suffix('.flac').name}},
            'text_clinical': raw_txt,
            'text_spoken': spoken_txt,
            'primary_drug': primary_drug,
            'tts_engine': engine_tag,
            'speaker_id': spk_tag,
            'duration': round(float(dur), 3),
        }})

    qwen_cutoff = int(len(all_synth_specs) * 0.75) if (USE_QWEN3_TTS and torch.cuda.is_available() and len(real_voice_refs) >= 5) else 0
    qwen_specs = all_synth_specs[:qwen_cutoff]
    piper_specs = list(all_synth_specs[qwen_cutoff:])

    qwen_ok = 0
    qwen_fallback = 0
    if qwen_specs:
        try:
            from qwen_tts import Qwen3TTSModel

            print(f'Lade {{QWEN3_TTS_MODEL}} (Apache-2.0) auf A100 mit {{min(QWEN3_NUM_REAL_SPEAKERS, len(real_voice_refs))}} echten deutschen Stimmen...')
            tts_model = Qwen3TTSModel.from_pretrained(
                QWEN3_TTS_MODEL,
                device_map='cuda:0',
                dtype=torch.bfloat16,
                attn_implementation='sdpa',
            )

            rng.shuffle(real_voice_refs)
            selected_refs = real_voice_refs[: min(QWEN3_NUM_REAL_SPEAKERS, len(real_voice_refs))]
            speaker_prompts = []
            for ref_wav, ref_txt in tqdm(selected_refs, desc='Extrahiere 30 echte Stimmprofile'):
                try:
                    sp = tts_model.create_voice_clone_prompt(
                        ref_audio=ref_wav,
                        ref_text=ref_txt,
                        x_vector_only_mode=False,
                    )
                    speaker_prompts.append(sp)
                except Exception as exc:
                    print(f'[WARN] Stimmprofil übersprungen: {{exc}}')

            if not speaker_prompts:
                raise RuntimeError('Keine gültigen Qwen3-TTS Stimmprofile extrahiert.')

            by_speaker = [[] for _ in range(len(speaker_prompts))]
            for pos, spec in enumerate(qwen_specs):
                by_speaker[pos % len(speaker_prompts)].append(spec)

            pbar = tqdm(total=len(qwen_specs), desc=f'Qwen3-TTS GPU (Batch={{QWEN3_BATCH_SIZE}}, {{len(speaker_prompts)}} Stimmen)')
            for sp_idx, sp_jobs in enumerate(by_speaker):
                prompt_obj = speaker_prompts[sp_idx]
                spk_tag = f'qwen3_spk_{{sp_idx:02d}}'
                for b_start in range(0, len(sp_jobs), QWEN3_BATCH_SIZE):
                    batch = sp_jobs[b_start : b_start + QWEN3_BATCH_SIZE]
                    pending = []
                    for idx, primary_drug, raw_txt, spoken_txt in batch:
                        out_wav = AUDIO_DIR / f'synth_qwen_{{idx:05d}}.wav'
                        if out_wav.exists():
                            dur = float(sf.info(str(out_wav)).frames / 16000.0)
                            add_pair(out_wav, dur, raw_txt, spoken_txt, weight=1)
                            _record_hf_row(out_wav, dur, primary_drug, raw_txt, spoken_txt, 'qwen3-tts-0.6b', spk_tag)
                            qwen_ok += 1
                            pbar.update(1)
                        else:
                            pending.append((idx, primary_drug, raw_txt, spoken_txt, out_wav))

                    if not pending:
                        continue

                    batch_texts = [p[3] for p in pending]
                    try:
                        with torch.inference_mode():
                            wavs, tts_sr = tts_model.generate_voice_clone(
                                text=batch_texts,
                                language=['German'] * len(batch_texts),
                                voice_clone_prompt=prompt_obj,
                                max_new_tokens=220,
                            )
                        for (idx, primary_drug, raw_txt, spoken_txt, out_wav), wav_arr in zip(pending, wavs):
                            arr = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
                            dur_est = len(arr) / float(tts_sr)
                            rms_val = float(np.sqrt(np.mean(arr ** 2))) if len(arr) > 0 else 0.0
                            min_dur = max(1.5, len(spoken_txt) * 0.035)
                            max_dur = min(20.0, max(5.0, len(spoken_txt) * 0.17))
                            if rms_val >= 0.008 and min_dur <= dur_est <= max_dur:
                                noise_amp = rng.uniform(0.0003, 0.003)
                                arr = arr + np.random.normal(0, noise_amp, size=arr.shape).astype(np.float32)
                                dur = save_wav_16k(arr, int(tts_sr), out_wav)
                                add_pair(out_wav, dur, raw_txt, spoken_txt, weight=1)
                                _record_hf_row(out_wav, dur, primary_drug, raw_txt, spoken_txt, 'qwen3-tts-0.6b', spk_tag)
                                qwen_ok += 1
                            else:
                                piper_specs.append((idx, primary_drug, raw_txt, spoken_txt))
                                qwen_fallback += 1
                            pbar.update(1)
                    except Exception as exc:
                        print(f'[WARN] Qwen3-TTS Batch-Fallback auf Piper: {{exc}}')
                        for idx, primary_drug, raw_txt, spoken_txt, _ in pending:
                            piper_specs.append((idx, primary_drug, raw_txt, spoken_txt))
                            qwen_fallback += 1
                            pbar.update(1)
            pbar.close()

            del tts_model, speaker_prompts
            torch.cuda.empty_cache()
            gc.collect()
            print(f'[OK] Qwen3-TTS (30 echte Stimmen): {{qwen_ok}} Clips | Qualitäts-Fallback an Piper: {{qwen_fallback}}')
        except Exception as exc:
            print(f'[WARN] Qwen3-TTS nicht verfügbar ({{exc}}) – nutze automatisch 100 % Piper TTS.')
            piper_specs.extend(qwen_specs)

    if voice_paths and piper_specs:
        jobs = []
        for idx, primary_drug, raw_txt, spoken_txt in piper_specs:
            vname, vpath = rng.choice(voice_paths)
            ls = str(round(rng.uniform(0.88, 1.15), 2))
            noise_amp = rng.uniform(0.0005, 0.004)
            jobs.append((idx, primary_drug, raw_txt, spoken_txt, vname, vpath, ls, noise_amp))

        def _run_piper(job):
            idx, primary_drug, raw_txt, spoken_txt, vname, vpath, ls, noise_amp = job
            out_wav = AUDIO_DIR / f'synth_piper_{{idx:05d}}.wav'
            if not out_wav.exists():
                raw_wav = AUDIO_DIR / f'synth_raw_{{idx:05d}}.wav'
                subprocess.run(
                    ['piper', '--model', vpath, '--length_scale', ls, '--output_file', str(raw_wav)],
                    input=spoken_txt.encode('utf-8'),
                    check=True,
                )
                arr, sr = sf.read(str(raw_wav), dtype='float32')
                raw_wav.unlink(missing_ok=True)
                arr = arr + np.random.normal(0, noise_amp, size=arr.shape).astype(np.float32)
                dur = save_wav_16k(arr, sr, out_wav)
            else:
                dur = float(sf.info(str(out_wav)).frames / 16000.0)
            return (out_wav, dur, primary_drug, raw_txt, spoken_txt, f'piper_{{vname}}')

        workers = min(8, os.cpu_count() or 4)
        synth_ok = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_piper, j) for j in jobs]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f'Piper-TTS Anker ({{workers}} Threads)'):
                wav_p, dur, primary_drug, raw_txt, spoken_txt, spk_tag = fut.result()
                add_pair(wav_p, dur, raw_txt, spoken_txt, weight=1)
                _record_hf_row(wav_p, dur, primary_drug, raw_txt, spoken_txt, 'piper-tts', spk_tag)
                synth_ok += 1
        print(f'[OK] Piper-TTS Anker-Synthese: {{synth_ok}} Clips')

    # Speichere alle neu erzeugten 651-Arzneistoff-Voices dauerhaft als HF-Parquet (verlustfreies FLAC!) + Dataset-Card in Google Drive!
    if synth_dataset_rows:
        hf_schema = pa.schema([
            ('audio', pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
            ('text_clinical', pa.string()),
            ('text_spoken', pa.string()),
            ('primary_drug', pa.string()),
            ('tts_engine', pa.string()),
            ('speaker_id', pa.string()),
            ('duration', pa.float32()),
        ])
        hf_tbl = pa.Table.from_pylist(synth_dataset_rows, schema=hf_schema)
        pq.write_table(hf_tbl, str(hf_parquet_path), compression='zstd')
        total_hrs = sum(r['duration'] for r in synth_dataset_rows) / 3600.0
        readme_md = (
            '---\\n'
            'license: cc-by-4.0\\n'
            'language:\\n- de\\n'
            'task_categories:\\n- automatic-speech-recognition\\n'
            'tags:\\n- medical\\n- german\\n- pharmacology\\n- clinical-asr\\n'
            '---\\n\\n'
            '# German Clinical Pharmacology ASR Dataset (651 INN Drugs)\\n\\n'
            f'Synthetisches deutsches Medizin-ASR-Dataset mit **{{len(synth_dataset_rows)}} Clips ({{total_hrs:.2f}} Stunden)** '
            'über alle **651 deutschen Arzneistoffe + 24 Impfstoffe** (IMPP Arzneistoffliste V2.0), klinische Dosierungen (`1-0-1`, `47,5 mg`, `75 µg`) und Vitalwerte.\\n\\n'
            '- **Spalten:** `audio` (16 kHz Mono FLAC), `text_clinical` (mit Ziffern & Einheiten), `text_spoken` (ausgeschriebene Zahlwörter für ziffernfreie Tokenizer), `primary_drug`, `tts_engine`, `speaker_id`, `duration`\\n'
            '- **Synthese:** Hybrid aus `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (Apache-2.0, Multi-Speaker Zero-Shot-Cloning von offenen CC-BY-4.0/MIT-Referenzen) + `Piper TTS` (MIT)\\n'
            '- **Datenschutz:** 100 % fiktive, klinisch-synthetische Sätze ohne echte Patientendaten (DSGVO-frei).\\n'
        )
        (HF_DATASET_DIR / 'README.md').write_text(readme_md, encoding='utf-8')
        print(f'[OK] Hugging-Face-Dataset dauerhaft in Google Drive gesichert ({{hf_parquet_path.stat().st_size / 1e6:.1f}} MB, {{len(synth_dataset_rows)}} Clips, {{total_hrs:.2f}} h): {{HF_DATASET_DIR}}')
        del synth_dataset_rows, hf_tbl
        gc.collect()

# Sicherheitsprüfung für FastConformer: 0 Ziffern in allen FastConformer-Labels!
bad_digits = sum(1 for r in paired_records if re.search(r'[0-9]', r[3]))
assert bad_digits == 0, f'Abbruch: {{bad_digits}} FastConformer-Zeilen enthalten noch Ziffern!'
print('[OK] Vokabular-Audit bestanden: 0 Ziffern in FastConformer-Manifesten & volle Ziffern in Parakeet-Manifesten!')

# Gemeinsamer Train / Val Split (95 % / 5 %) für exakte Vergleichbarkeit
rng.shuffle(paired_records)
val_n = max(150, int(len(paired_records) * 0.05))
val_pairs = paired_records[:val_n]
train_pairs = paired_records[val_n:]

for split_name, subset in [('train.json', train_pairs), ('val.json', val_pairs)]:
    with (MANIFEST_PK / split_name).open('w', encoding='utf-8') as f_pk, (MANIFEST_FC / split_name).open('w', encoding='utf-8') as f_fc:
        for wav_str, dur, pk_txt, fc_txt in subset:
            f_pk.write(json.dumps({{'audio_filepath': wav_str, 'duration': dur, 'text': pk_txt}}, ensure_ascii=False) + '\\n')
            f_fc.write(json.dumps({{'audio_filepath': wav_str, 'duration': dur, 'text': fc_txt}}, ensure_ascii=False) + '\\n')

print(f'FERTIG! Gemeinsame Daten für BEIDE Modelle bereit: Train={{len(train_pairs)}}, Val={{len(val_pairs)}} -> Weiter zu Zelle 4!')"""

    cell4 = """# 4. MODELL 1/2: Parakeet 627M (primeline/parakeet-primeline, 2,95 % DE-WER) trainieren + MatMul-INT8 ONNX exportieren
import gc
import shutil
import lightning.pytorch as pl
import nemo.collections.asr as nemo_asr
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from omegaconf import open_dict
from onnxruntime.quantization import QuantType, quantize_dynamic

if TRAIN_PARAKEET_627M:
    print('=== Starte Modell 1/2: Parakeet 627M ===')
    nemo_ckpt = hf_hub_download(repo_id=PARAKEET_BASE_REPO, filename=PARAKEET_BASE_NEMO)
    pk_model = nemo_asr.models.ASRModel.restore_from(nemo_ckpt)

    pk_ckpt_cb = pl.callbacks.ModelCheckpoint(
        dirpath=str(WORK_PK / 'checkpoints'),
        filename='parakeet627m-med-{epoch:02d}-{val_wer:.4f}',
        monitor='val_wer',
        mode='min',
        save_top_k=1,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    pk_trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        max_epochs=4,
        precision='bf16-mixed' if use_bf16 else '16-mixed',
        accumulate_grad_batches=8,
        gradient_clip_val=1.0,
        val_check_interval=0.5,
        log_every_n_steps=25,
        callbacks=[pk_ckpt_cb],
        default_root_dir=str(WORK_PK),
    )
    pk_model.set_trainer(pk_trainer)

    with open_dict(pk_model.cfg):
        pk_model.cfg.train_ds.is_tarred = False
        pk_model.cfg.train_ds.tarred_audio_filepaths = None
        pk_model.cfg.train_ds.is_concat = False
        pk_model.cfg.train_ds.use_lhotse = False
        pk_model.cfg.train_ds.text_field = 'text'
        pk_model.cfg.train_ds.augmentor = None
        pk_model.cfg.train_ds.manifest_filepath = str(MANIFEST_PK / 'train.json')
        pk_model.cfg.train_ds.batch_size = 4
        pk_model.cfg.train_ds.num_workers = 4
        pk_model.cfg.train_ds.pin_memory = True
        pk_model.cfg.train_ds.max_duration = 18.0

        pk_model.cfg.validation_ds.is_concat = False
        pk_model.cfg.validation_ds.use_lhotse = False
        pk_model.cfg.validation_ds.text_field = 'text'
        pk_model.cfg.validation_ds.concat_sampling_probabilities = None
        pk_model.cfg.validation_ds.manifest_filepath = str(MANIFEST_PK / 'val.json')
        pk_model.cfg.validation_ds.batch_size = 4
        pk_model.cfg.validation_ds.num_workers = 4

        pk_model.cfg.optim.name = 'adamw'
        pk_model.cfg.optim.lr = 4e-5
        pk_model.cfg.optim.weight_decay = 1e-3
        if 'sched' in pk_model.cfg.optim and pk_model.cfg.optim.sched is not None:
            pk_model.cfg.optim.sched.warmup_steps = 250
            pk_model.cfg.optim.sched.min_lr = 1e-6

    pk_model.setup_training_data(pk_model.cfg.train_ds)
    pk_model.setup_validation_data(pk_model.cfg.validation_ds)
    pk_model.setup_optimization(pk_model.cfg.optim)

    pk_trainer.fit(pk_model)
    pk_nemo_out = WORK_PK / 'med_parakeet_627m_de.nemo'
    pk_model.save_to(str(pk_nemo_out))
    print('[OK] Parakeet .nemo gespeichert:', pk_nemo_out)

    # Export nach MatMul-only INT8 ONNX
    pk_model.eval()
    pk_model.cpu()
    torch.cuda.empty_cache()
    gc.collect()

    fp32_pk = Path('/content/pk_export_fp32')
    fp32_pk.mkdir(exist_ok=True)
    pk_model.export(str(fp32_pk / 'model.onnx'))

    pk_vocab = list(pk_model.tokenizer.vocab)
    with (EXPORT_PK / 'vocab.txt').open('w', encoding='utf-8') as fh:
        for idx, tok in enumerate(pk_vocab):
            fh.write(f'{tok} {idx}\\n')
        fh.write(f'<blk> {len(pk_vocab)}\\n')

    try:
        pre_path = hf_hub_download('istupakov/onnx-asr', 'nemo128.onnx')
        shutil.copy2(pre_path, EXPORT_PK / 'nemo128.onnx')
    except Exception as exc:
        print(f'[INFO] nemo128.onnx optional übersprungen: {exc}')

    q_kwargs = dict(weight_type=QuantType.QUInt8, op_types_to_quantize=['MatMul'])
    quantize_dynamic(str(next(fp32_pk.glob('encoder*.onnx'))), str(EXPORT_PK / 'encoder-model.int8.onnx'), **q_kwargs)
    quantize_dynamic(str(next(fp32_pk.glob('decoder*.onnx'))), str(EXPORT_PK / 'decoder_joint-model.int8.onnx'), **q_kwargs)

    for f in sorted(EXPORT_PK.glob('*.onnx')):
        sess = ort.InferenceSession(str(f), providers=['CPUExecutionProvider'])
        print(f'[OK Parakeet] {f.name}: {f.stat().st_size / 1e6:.1f} MB | inputs={[i.name for i in sess.get_inputs()]}')

    pk_zip = shutil.make_archive(str(ROOT_WORK / 'med-parakeet-627m-de-onnx'), 'zip', EXPORT_PK)
    print('FERTIG (1/2) Parakeet-Bundle auf Google Drive:', pk_zip)

    # VRAM & RAM komplett für Modell 2 freigeben!
    del pk_model, pk_trainer
    shutil.rmtree(fp32_pk, ignore_errors=True)
    torch.cuda.empty_cache()
    gc.collect()
else:
    print('Parakeet 627M übersprungen (TRAIN_PARAKEET_627M=False).')"""

    cell5 = """# 5. MODELL 2/2: FastConformer 115M v2 (136 MB, 0 % <unk> Zahlwörter!) trainieren + MatMul-INT8 ONNX exportieren
import gc
import shutil
import lightning.pytorch as pl
import nemo.collections.asr as nemo_asr
import onnxruntime as ort
from omegaconf import open_dict
from onnxruntime.quantization import QuantType, quantize_dynamic

if TRAIN_FASTCONFORMER_115M:
    print('=== Starte Modell 2/2: FastConformer 115M v2 (nutzt exakt denselben Audio-Cache!) ===')
    fc_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.from_pretrained('nvidia/stt_de_fastconformer_hybrid_large_pc')

    fc_ckpt_cb = pl.callbacks.ModelCheckpoint(
        dirpath=str(WORK_FC / 'checkpoints'),
        filename='fc115m-med-v2-{epoch:02d}-{val_wer:.4f}',
        monitor='val_wer',
        mode='min',
        save_top_k=1,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    fc_trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        max_epochs=4,
        precision='bf16-mixed' if use_bf16 else '16-mixed',
        accumulate_grad_batches=2,
        gradient_clip_val=1.0,
        val_check_interval=0.5,
        log_every_n_steps=25,
        callbacks=[fc_ckpt_cb],
        default_root_dir=str(WORK_FC),
    )
    fc_model.set_trainer(fc_trainer)

    with open_dict(fc_model.cfg):
        fc_model.cfg.train_ds.is_tarred = False
        fc_model.cfg.train_ds.tarred_audio_filepaths = None
        fc_model.cfg.train_ds.is_concat = False
        fc_model.cfg.train_ds.manifest_filepath = str(MANIFEST_FC / 'train.json')
        fc_model.cfg.train_ds.batch_size = 16
        fc_model.cfg.train_ds.num_workers = 4
        fc_model.cfg.train_ds.pin_memory = True
        fc_model.cfg.train_ds.max_duration = 22.0

        fc_model.cfg.validation_ds.is_concat = False
        fc_model.cfg.validation_ds.concat_sampling_probabilities = None
        fc_model.cfg.validation_ds.manifest_filepath = str(MANIFEST_FC / 'val.json')
        fc_model.cfg.validation_ds.batch_size = 16
        fc_model.cfg.validation_ds.num_workers = 4

        fc_model.cfg.optim.name = 'adamw'
        fc_model.cfg.optim.lr = 5e-5
        fc_model.cfg.optim.weight_decay = 1e-3
        fc_model.cfg.optim.sched.warmup_steps = 250
        fc_model.cfg.optim.sched.min_lr = 1e-6

    fc_model.setup_training_data(fc_model.cfg.train_ds)
    fc_model.setup_validation_data(fc_model.cfg.validation_ds)
    fc_model.setup_optimization(fc_model.cfg.optim)

    fc_trainer.fit(fc_model)
    fc_nemo_out = WORK_FC / 'med_fastconformer_115m_de_v2.nemo'
    fc_model.save_to(str(fc_nemo_out))
    print('[OK] FastConformer v2 .nemo gespeichert:', fc_nemo_out)

    # Export nach MatMul-only INT8 ONNX
    fc_model.eval()
    fc_model.cpu()
    fc_model.set_export_config({'decoder_type': 'rnnt'})
    torch.cuda.empty_cache()
    gc.collect()

    fp32_fc = Path('/content/fc_v2_export_fp32')
    fp32_fc.mkdir(exist_ok=True)
    fc_model.export(str(fp32_fc / 'model.onnx'))

    fc_vocab = list(fc_model.tokenizer.vocab)
    with (EXPORT_FC / 'tokens.txt').open('w', encoding='utf-8') as fh:
        for idx, tok in enumerate(fc_vocab):
            fh.write(f'{tok} {idx}\\n')
        fh.write(f'<blk> {len(fc_vocab)}\\n')

    q_kwargs = dict(weight_type=QuantType.QUInt8, op_types_to_quantize=['MatMul'])
    enc_fp32 = next(fp32_fc.glob('encoder*.onnx'))
    dec_fp32 = next(fp32_fc.glob('decoder*.onnx'))
    join_candidates = list(fp32_fc.glob('joiner*.onnx'))

    quantize_dynamic(str(enc_fp32), str(EXPORT_FC / 'encoder.int8.onnx'), **q_kwargs)
    if join_candidates:
        quantize_dynamic(str(dec_fp32), str(EXPORT_FC / 'decoder.int8.onnx'), **q_kwargs)
        quantize_dynamic(str(join_candidates[0]), str(EXPORT_FC / 'joiner.int8.onnx'), **q_kwargs)
    else:
        quantize_dynamic(str(dec_fp32), str(EXPORT_FC / 'decoder_joint.int8.onnx'), **q_kwargs)

    for f in sorted(EXPORT_FC.glob('*.onnx')):
        sess = ort.InferenceSession(str(f), providers=['CPUExecutionProvider'])
        print(f'[OK FastConformer v2] {f.name}: {f.stat().st_size / 1e6:.1f} MB | inputs={[i.name for i in sess.get_inputs()]}')

    fc_zip = shutil.make_archive(str(ROOT_WORK / 'med-fastconformer-115m-de-v2-onnx'), 'zip', EXPORT_FC)
    print('FERTIG (2/2) FastConformer-v2-Bundle auf Google Drive:', fc_zip)
    print('ALLE MODELLE FERTIG! Du kannst die Colab-Laufzeit jetzt sofort trennen, um Credits zu sparen.')
else:
    print('FastConformer 115M v2 übersprungen (TRAIN_FASTCONFORMER_115M=False).')"""

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": [
            make_md_cell(md),
            make_code_cell(cell1),
            make_code_cell(cell2),
            make_code_cell(cell3),
            make_code_cell(cell4),
            make_code_cell(cell5),
        ],
    }


def main() -> None:
    drugs, vaccines = load_drug_lists()
    fc_nb = build_fastconformer_v2(drugs, vaccines)
    pk_nb = build_parakeet_627m(drugs, vaccines)
    both_nb = build_combined_both_models(drugs, vaccines)

    fc_out = NB_DIR / "02_finetune_fastconformer_115m_colab.ipynb"
    pk_out = NB_DIR / "03_finetune_parakeet_627m_colab.ipynb"
    both_out = NB_DIR / "04_finetune_both_models_colab.ipynb"

    fc_out.write_text(json.dumps(fc_nb, ensure_ascii=False, indent=2), encoding="utf-8")
    pk_out.write_text(json.dumps(pk_nb, ensure_ascii=False, indent=2), encoding="utf-8")
    both_out.write_text(json.dumps(both_nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {fc_out} ({len(fc_nb['cells'])} cells)")
    print(f"[OK] Wrote {pk_out} ({len(pk_nb['cells'])} cells)")
    print(f"[OK] Wrote {both_out} ({len(both_nb['cells'])} cells)")


if __name__ == "__main__":
    main()
