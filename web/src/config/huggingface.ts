import type { EngineId } from '../engines/types';

export interface HuggingFaceArtifact {
  id: string;
  kind: 'model' | 'dataset';
  engineId?: EngineId;
  title: string;
  repoSlug: string;
  architecture: string;
  sizeLabel: string;
  ramRequirement: string;
  license: string;
  baseModel: string;
  summary: string;
  metrics: { label: string; value: string }[];
  files: { name: string; size: string }[];
}

/**
 * Set once the repositories are published to Hugging Face Hub.
 * When empty, the UI shows the prepared repository slugs and local serving status.
 */
export const HF_NAMESPACE = 'YayaMe13';

export const HF_ARTIFACTS: HuggingFaceArtifact[] = [
  {
    id: 'parakeet-627m-de',
    kind: 'model',
    engineId: 'mediform-parakeet-medical-de',
    title: 'Med-Parakeet 627M DE (ONNX INT8)',
    repoSlug: 'med-parakeet-627m-de-onnx',
    architecture: 'FastConformer-TDT · 627M Parameter · MatMul-INT8',
    sizeLabel: '707 MB',
    ramRequirement: 'ab 8 GB RAM',
    license: 'CC-BY-NC-4.0',
    baseModel: 'primeline/parakeet-primeline',
    summary:
      'Standardmodell für maximale medizinische Erkennungsgenauigkeit im Browser. Feinjustiert auf 50 h deutscher Klinik-, Wirkstoff- und Allgemeinsprache mit nativem 8.192-Token-SentencePiece-Vokabular inklusive Ziffern. Nur für nicht-kommerzielle Nutzung; kommerzielle Lizenzen auf Anfrage.',
    metrics: [
      { label: 'MultiMed-DE WER', value: '7,5 %' },
      { label: 'MultiMed Med-Recall', value: '94,4 %' },
      { label: 'FLEURS-DE WER', value: '6,4 %' },
      { label: 'Gold-Set WER', value: '19,4 %' },
      { label: 'Gold-Set Dosierung', value: '90,9 %' },
      { label: 'LASA-Verwechslungen', value: '0' },
    ],
    files: [
      { name: 'encoder-model.int8.onnx', size: '653 MB' },
      { name: 'decoder_joint-model.int8.onnx', size: '53,6 MB' },
      { name: 'nemo128.onnx', size: '0,1 MB' },
      { name: 'vocab.txt', size: '0,1 MB' },
    ],
  },
  {
    id: 'fastconformer-115m-de',
    kind: 'model',
    engineId: 'nemo-fastconformer-de-115m',
    title: 'Med-FastConformer 115M DE (ONNX INT8)',
    repoSlug: 'med-fastconformer-115m-de-onnx',
    architecture: 'FastConformer-RNNT · 115M Parameter · MatMul-INT8',
    sizeLabel: '149 MB',
    ramRequirement: 'ab 4 GB RAM',
    license: 'CC-BY-NC-4.0',
    baseModel: 'nvidia/stt_de_fastconformer_hybrid_large_pc',
    summary:
      'Ressourcenschonendes Leichtgewichtsmodell für ältere Klinik-Arbeitsplätze mit 4 GB RAM oder schwächerer CPU. Variable-Length-Encoder ohne 30-Sekunden-Padding für niedrige Latenz bei kurzen Diktaten. Nur für nicht-kommerzielle Nutzung.',
    metrics: [
      { label: 'MultiMed-DE WER', value: '14,5 %' },
      { label: 'MultiMed Med-Recall', value: '82,2 %' },
      { label: 'FLEURS-DE WER', value: '10,4 %' },
      { label: 'Gold-Set Negation', value: '100,0 %' },
      { label: 'LASA-Verwechslungen', value: '0' },
      { label: 'CPU-Tempo', value: '~30–60x Echtzeit' },
    ],
    files: [
      { name: 'encoder.int8.onnx', size: '131,7 MB' },
      { name: 'decoder_joint.int8.onnx', size: '17,2 MB' },
      { name: 'tokens.txt', size: '0,01 MB' },
    ],
  },
  {
    id: 'med-arztbrief-lfm25-1.2b-de',
    kind: 'model',
    title: 'Med-Arztbrief LFM2.5 1.2B DE (ONNX Q4 / Q4F16)',
    repoSlug: 'med-arztbrief-lfm25-1.2b-de-onnx',
    architecture: 'LFM2.5 Hybrid Conv+Attention · 1.2B Parameter · LoRA DE-Med · Q4/Q4F16',
    sizeLabel: '799 MB (WebGPU) / 885 MB (CPU)',
    ramRequirement: 'ab 4–8 GB RAM',
    license: 'CC-BY-NC-4.0',
    baseModel: 'LiquidAI/LFM2.5-1.2B-Instruct',
    summary:
      'Spezialisiertes lokales Arztbrief-SLM für abschnittsweise Formulierung (Anamnese, Befund, Verlauf, Procedere) direkt im Browser via Transformers.js v4. Trainiert per 1:1-Reverse-Back-Translation mit bidirektionalem Fakten-Wächter, Teilbefund-Slices und LoRA (completion-only loss). Nur für nicht-kommerzielle Nutzung.',
    metrics: [
      { label: 'Stresstest Halluzinationen', value: '0,0 %' },
      { label: 'Stresstest Zahlen-Erhalt', value: '95,5 %' },
      { label: 'Gold-1:1 Stil-F1', value: '49,4 %' },
      { label: 'Organ-Halluzinationen', value: '0' },
      { label: 'Seitenfehler (re/li)', value: '0' },
      { label: 'Inferenz-Tempo', value: '46,5 Tok/s (L4)' },
    ],
    files: [
      { name: 'onnx/model_q4f16.onnx (+data)', size: '799 MB' },
      { name: 'onnx/model_q4.onnx (+data)', size: '885 MB' },
      { name: 'tokenizer.json', size: '4,5 MB' },
    ],
  },
  {
    id: 'arzneistoffe-de-651',
    kind: 'dataset',
    title: 'Arzneistoffe-DE-651 (Audio-Korpus)',
    repoSlug: 'arzneistoffe-de-651-audio',
    architecture: 'Parquet · 16 kHz FLAC verlustfrei · 2.169 Clips (5,33 h)',
    sizeLabel: '337 MB',
    ramRequirement: 'Training / Forschung',
    license: 'CC-BY-NC-4.0',
    baseModel: 'IMPP M2-Arzneistoffliste + 30 deutsche Sprecherprofile (Qwen3-TTS)',
    summary:
      'Offener deutscher Audio-Datensatz zu allen 651 Arzneistoffen der IMPP-M2-Liste in realistischen klinischen Dosierungs- und Verordnungssätzen über 30 unterschiedliche Sprecherprofile. Nur für nicht-kommerzielle Forschung und Entwicklung.',
    metrics: [
      { label: 'Wirkstoffe', value: '651 INN' },
      { label: 'Clips', value: '2.169' },
      { label: 'Dauer', value: '5,33 h' },
      { label: 'Sprecherprofile', value: '30 (DE)' },
      { label: 'Audioformat', value: '16 kHz FLAC' },
      { label: 'Lizenz', value: 'CC-BY-NC-4.0' },
    ],
    files: [{ name: 'data/train-00000-of-00001.parquet', size: '337 MB' }],
  },
];

export function getHuggingFaceRepoId(artifact: HuggingFaceArtifact): string | null {
  const ns = HF_NAMESPACE.trim();
  if (!ns) return null;
  return `${ns}/${artifact.repoSlug}`;
}

export function getHuggingFaceUrl(artifact: HuggingFaceArtifact): string | null {
  const repoId = getHuggingFaceRepoId(artifact);
  if (!repoId) return null;
  return artifact.kind === 'dataset'
    ? `https://huggingface.co/datasets/${repoId}`
    : `https://huggingface.co/${repoId}`;
}
