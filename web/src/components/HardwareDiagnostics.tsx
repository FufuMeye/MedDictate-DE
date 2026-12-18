import { Cpu, ShieldCheck, AlertTriangle, X } from 'lucide-react';
import { ENGINE_REGISTRY } from '../config/engines';
import type { EdgeLocalAvailabilityStatus } from '../engines/edgeLocalSpeech';
import type { HardwareReport } from '../engines/hardware';

interface HardwareDiagnosticsProps {
  open: boolean;
  onClose: () => void;
  hardware: HardwareReport | null;
  edgeStatus: EdgeLocalAvailabilityStatus | null;
  onSelectRecommended: () => void;
}

export function HardwareDiagnostics({
  open,
  onClose,
  hardware,
  edgeStatus,
  onSelectRecommended,
}: HardwareDiagnosticsProps) {
  if (!open) return null;

  const recommended = hardware ? ENGINE_REGISTRY[hardware.recommendedEngine] : null;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">
            <Cpu size={18} /> Klinikrechner Hardware-Diagnose
          </h2>
          <button className="btn" onClick={onClose} aria-label="Schließen">
            <X size={16} />
          </button>
        </div>

        {!hardware ? (
          <p>Analysiere Browser- und CPU-Fähigkeiten...</p>
        ) : (
          <>
            <table className="data-table">
              <tbody>
                <tr>
                  <th>Browser</th>
                  <td>{hardware.browserSummary}</td>
                </tr>
                <tr>
                  <th>Logische CPU-Kerne</th>
                  <td className="mono">{hardware.cpuCores} Kerne</td>
                </tr>
                <tr>
                  <th>Empfohlene WASM-Threads</th>
                  <td className="mono">
                    {hardware.recommendedWasmThreads} Thread{hardware.recommendedWasmThreads > 1 ? 's' : ''}
                  </td>
                </tr>
                <tr>
                  <th>Cross-Origin Isolated (COOP/COEP)</th>
                  <td>
                    {hardware.crossOriginIsolated ? (
                      <span className="badge badge-success">Aktiv (Multi-Thread SharedArrayBuffer)</span>
                    ) : (
                      <span className="badge badge-warning">Inaktiv (Fallback auf 1 Thread)</span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>WASM SIMD</th>
                  <td>
                    {hardware.wasmSimdSupported ? (
                      <span className="badge badge-success">Unterstützt</span>
                    ) : (
                      <span className="badge badge-danger">Nicht unterstützt</span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>Geschätzter RAM (deviceMemory)</th>
                  <td className="mono">
                    {hardware.deviceMemoryGb !== null ? `~${hardware.deviceMemoryGb} GB` : 'Vom Browser verborgen'}
                  </td>
                </tr>
                <tr>
                  <th>WebGPU (optional)</th>
                  <td>
                    {hardware.webGpuAvailable ? (
                      <span className="badge badge-info">Verfügbar (CPU bleibt Standard)</span>
                    ) : (
                      <span className="badge badge-neutral">Nicht verfügbar (reiner CPU-Betrieb)</span>
                    )}
                  </td>
                </tr>
                <tr>
                  <th>Edge On-Device Speech API (de-DE)</th>
                  <td>
                    {edgeStatus?.supported ? (
                      <span className="badge badge-success">{edgeStatus.status}</span>
                    ) : (
                      <span className="badge badge-neutral">Nicht lokal verfügbar</span>
                    )}
                    {edgeStatus && (
                      <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 4 }}>
                        {edgeStatus.reason}
                      </div>
                    )}
                  </td>
                </tr>
              </tbody>
            </table>

            {!hardware.crossOriginIsolated && (
              <div className="alert alert-warning">
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>Hinweis für Klinik-IT:</strong> Ohne die Header{' '}
                  <code className="mono">Cross-Origin-Opener-Policy: same-origin</code> und{' '}
                  <code className="mono">Cross-Origin-Embedder-Policy: require-corp</code> läuft WASM im
                  Single-Thread-Modus (ca. 2–3× langsamer). Siehe <code className="mono">deploy/nginx.conf</code>.
                </div>
              </div>
            )}

            {hardware.parakeetRamWarning && (
              <div className="alert alert-warning">
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>8-GB-RAM-Hinweis:</strong> <code className="mono">Mediform/parakeet-medical-de</code>{' '}
                  belegt ca. 1,0–1,6 GB im Browser-Tab. Auf 8-GB-Klinikrechnern mit offenem KIS im Benchmark-Labor
                  gezielt auf Stabilität prüfen oder <code className="mono">FastConformer 115M</code> /{' '}
                  <code className="mono">Whisper-Tiny DE</code> bevorzugen.
                </div>
              </div>
            )}

            {recommended && (
              <div className="alert alert-success">
                <ShieldCheck size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div style={{ flex: 1 }}>
                  <strong>Empfohlene Standard-Engine für diesen PC:</strong> {recommended.label}
                  <div style={{ marginTop: 6 }}>
                    <button
                      className="btn btn-primary"
                      onClick={() => {
                        onSelectRecommended();
                        onClose();
                      }}
                    >
                      Empfehlung übernehmen
                    </button>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
