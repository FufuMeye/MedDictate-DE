import { useState } from 'react';
import { ExternalLink, Check, Copy, ArrowRight, Database, Cpu } from 'lucide-react';
import {
  HF_ARTIFACTS,
  getHuggingFaceRepoId,
  getHuggingFaceUrl,
  type HuggingFaceArtifact,
} from '../config/huggingface';
import type { EngineId } from '../engines/types';

interface ModelsHubViewProps {
  selectedEngine: EngineId;
  onUseModel: (engineId: EngineId) => void;
}

export function ModelsHubView({ selectedEngine, onUseModel }: ModelsHubViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const copyCommand = async (artifact: HuggingFaceArtifact) => {
    const repoId = getHuggingFaceRepoId(artifact) ?? `<dein-hf-name>/${artifact.repoSlug}`;
    const cmd =
      artifact.kind === 'dataset'
        ? `hf download ${repoId} --repo-type dataset`
        : `hf download ${repoId}`;
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedId(artifact.id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      setCopiedId(null);
    }
  };

  return (
    <div className="doc-page">
      <header className="doc-page-header">
        <h2>Modelle &amp; Hugging Face</h2>
        <p className="doc-lead">
          Alle lokal integrierten ONNX-Modelle und Trainingsressourcen für den eigenen Einsatz im
          Browser, in Klinik-Intranets oder für weiteres Finetuning.
        </p>
      </header>

      <div className="hub-list">
        {HF_ARTIFACTS.map((artifact) => {
          const repoId = getHuggingFaceRepoId(artifact);
          const hfUrl = getHuggingFaceUrl(artifact);
          const isActiveModel = artifact.engineId != null && artifact.engineId === selectedEngine;
          const cliCmd =
            artifact.kind === 'dataset'
              ? `hf download ${repoId ?? `<hf-user>/${artifact.repoSlug}`} --repo-type dataset`
              : `hf download ${repoId ?? `<hf-user>/${artifact.repoSlug}`}`;

          return (
            <article key={artifact.id} className="card hub-card">
              <div className="hub-card-top">
                <div>
                  <div className="hub-card-kicker">
                    {artifact.kind === 'dataset' ? <Database size={13} /> : <Cpu size={13} />}
                    <span>{artifact.kind === 'dataset' ? 'Datensatz' : 'ONNX-Browser-Modell'}</span>
                    <span className="hub-sep">&middot;</span>
                    <span>{artifact.license}</span>
                    <span className="hub-sep">&middot;</span>
                    <span>{artifact.sizeLabel}</span>
                    <span className="hub-sep">&middot;</span>
                    <span>{artifact.ramRequirement}</span>
                  </div>
                  <h3 className="hub-card-title">{artifact.title}</h3>
                  <div className="hub-card-arch">{artifact.architecture}</div>
                </div>

                <div className="hub-card-actions">
                  {artifact.engineId && (
                    <button
                      type="button"
                      className={`btn ${isActiveModel ? 'btn-soft' : 'btn-primary'}`}
                      onClick={() => onUseModel(artifact.engineId!)}
                    >
                      {isActiveModel ? (
                        <>
                          <Check size={14} /> Aktiv im Diktat
                        </>
                      ) : (
                        <>
                          Im Diktat nutzen <ArrowRight size={14} />
                        </>
                      )}
                    </button>
                  )}

                  {hfUrl ? (
                    <a
                      href={hfUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="btn"
                    >
                      Hugging Face <ExternalLink size={13} />
                    </a>
                  ) : (
                    <span className="badge badge-neutral">Lokal gehostet · HF-Upload bereit</span>
                  )}
                </div>
              </div>

              <p className="hub-card-summary">{artifact.summary}</p>

              <div className="hub-metrics-grid">
                {artifact.metrics.map((m) => (
                  <div key={m.label} className="hub-metric">
                    <span className="hub-metric-label">{m.label}</span>
                    <span className="hub-metric-value mono">{m.value}</span>
                  </div>
                ))}
              </div>

              <div className="hub-meta-row">
                <div className="hub-files">
                  <span className="hub-meta-title">Dateien</span>
                  <div className="hub-file-pills">
                    {artifact.files.map((f) => (
                      <span key={f.name} className="hub-file-pill mono">
                        {f.name} <span className="hub-file-size">{f.size}</span>
                      </span>
                    ))}
                  </div>
                </div>
                <div className="hub-base">
                  <span className="hub-meta-title">Basis</span>
                  <span className="mono hub-base-val">{artifact.baseModel}</span>
                </div>
              </div>

              <div className="hub-cli-bar">
                <code className="mono">{cliCmd}</code>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => void copyCommand(artifact)}
                  title="Download-Befehl kopieren"
                >
                  {copiedId === artifact.id ? <Check size={13} /> : <Copy size={13} />}
                  {copiedId === artifact.id ? 'Kopiert' : 'Kopieren'}
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
