import { useMemo, useState } from 'react';
import { Check, Copy, RotateCcw, ArrowRight } from 'lucide-react';
import {
  BEFUNDOMAT_SECTIONS,
  composeBefundomatText,
  composeVitalsText,
  computeGcsTotal,
  type BefundomatDomain,
  type BefundomatState,
} from '../letter/befundomatData';

interface BefundomatPanelProps {
  state: BefundomatState;
  onChange: (next: BefundomatState) => void;
  onApplyToTemplate: (befundText: string, vitalsText: string) => void;
}

const DOMAIN_TABS: { id: BefundomatDomain; label: string }[] = [
  { id: 'innere', label: 'Innere Medizin' },
  { id: 'neuro', label: 'Neurostatus & GCS' },
  { id: 'chirurgie', label: 'Chirurgie / Wunde' },
];

export function BefundomatPanel({ state, onChange, onApplyToTemplate }: BefundomatPanelProps) {
  const [activeDomain, setActiveDomain] = useState<BefundomatDomain>('innere');
  const [copied, setCopied] = useState(false);

  const befundText = useMemo(() => composeBefundomatText(state), [state]);
  const vitalsText = useMemo(() => composeVitalsText(state.vitals), [state.vitals]);
  const fullPreview = useMemo(
    () => [vitalsText, befundText].filter(Boolean).join('\n\n'),
    [vitalsText, befundText]
  );

  const visibleSections = useMemo(
    () => BEFUNDOMAT_SECTIONS.filter((s) => s.domain === activeDomain),
    [activeDomain]
  );

  const toggleSection = (id: string) => {
    onChange({
      ...state,
      activeSections: {
        ...state.activeSections,
        [id]: !state.activeSections[id],
      },
    });
  };

  const togglePathology = (sectionId: string, pathoId: string) => {
    const current = new Set(state.selectedPathologies[sectionId] ?? []);
    if (current.has(pathoId)) {
      current.delete(pathoId);
    } else {
      current.add(pathoId);
    }
    onChange({
      ...state,
      activeSections: {
        ...state.activeSections,
        [sectionId]: true,
      },
      selectedPathologies: {
        ...state.selectedPathologies,
        [sectionId]: Array.from(current),
      },
    });
  };

  const setDomainNormal = (domain: BefundomatDomain) => {
    const nextActive = { ...state.activeSections };
    const nextPathos = { ...state.selectedPathologies };
    for (const sec of BEFUNDOMAT_SECTIONS) {
      if (sec.domain === domain) {
        nextActive[sec.id] = true;
        nextPathos[sec.id] = [];
      }
    }
    onChange({
      ...state,
      activeSections: nextActive,
      selectedPathologies: nextPathos,
      gcs: domain === 'neuro' ? { ...state.gcs, enabled: true, eyes: 4, verbal: 5, motor: 6 } : state.gcs,
    });
  };

  const resetAllPathologies = () => {
    onChange({
      ...state,
      selectedPathologies: {},
      customNotes: {},
      gcs: state.gcs.enabled ? { enabled: true, eyes: 4, verbal: 5, motor: 6 } : state.gcs,
    });
  };

  const handleCopy = async () => {
    if (!fullPreview) return;
    try {
      await navigator.clipboard.writeText(fullPreview);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const gcsTotal = computeGcsTotal(state.gcs);

  return (
    <div className="letter-grid">
      {/* Left: Interactive Befundomat Controls */}
      <div className="letter-col">
        <div className="card befund-card">
          <div className="card-header">
            <h3 className="card-title">Vitalparameter</h3>
            <span className="befund-hint">Optional · fließen direkt in [Vitalparameter]</span>
          </div>
          <div className="vitals-grid">
            <label className="vital-field">
              <span>RR sys (mmHg)</span>
              <input
                className="input mono"
                inputMode="numeric"
                placeholder="125"
                value={state.vitals.rrSys}
                onChange={(e) =>
                  onChange({ ...state, vitals: { ...state.vitals, rrSys: e.target.value } })
                }
              />
            </label>
            <label className="vital-field">
              <span>RR dia (mmHg)</span>
              <input
                className="input mono"
                inputMode="numeric"
                placeholder="80"
                value={state.vitals.rrDia}
                onChange={(e) =>
                  onChange({ ...state, vitals: { ...state.vitals, rrDia: e.target.value } })
                }
              />
            </label>
            <label className="vital-field">
              <span>HF (/min)</span>
              <input
                className="input mono"
                inputMode="numeric"
                placeholder="72"
                value={state.vitals.hf}
                onChange={(e) =>
                  onChange({ ...state, vitals: { ...state.vitals, hf: e.target.value } })
                }
              />
            </label>
            <label className="vital-field">
              <span>SpO2 (%)</span>
              <input
                className="input mono"
                inputMode="numeric"
                placeholder="98"
                value={state.vitals.spo2}
                onChange={(e) =>
                  onChange({ ...state, vitals: { ...state.vitals, spo2: e.target.value } })
                }
              />
            </label>
            <label className="vital-field">
              <span>Temp (°C)</span>
              <input
                className="input mono"
                inputMode="decimal"
                placeholder="36,8"
                value={state.vitals.temp}
                onChange={(e) =>
                  onChange({ ...state, vitals: { ...state.vitals, temp: e.target.value } })
                }
              />
            </label>
            <label className="vital-field">
              <span>AF (/min)</span>
              <input
                className="input mono"
                inputMode="numeric"
                placeholder="14"
                value={state.vitals.af}
                onChange={(e) =>
                  onChange({ ...state, vitals: { ...state.vitals, af: e.target.value } })
                }
              />
            </label>
          </div>
        </div>

        <div className="card befund-card">
          <div className="card-header">
            <div className="model-segmented" role="tablist" aria-label="Befundomat Fachbereiche">
              {DOMAIN_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={activeDomain === tab.id}
                  className={`model-seg-btn ${activeDomain === tab.id ? 'active' : ''}`}
                  onClick={() => setActiveDomain(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <div className="doc-toolbar-group">
              <button
                type="button"
                className="btn btn-soft"
                onClick={() => setDomainNormal(activeDomain)}
              >
                Normalbefund setzen
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={resetAllPathologies}
                title="Alle Pathologien zurücksetzen"
              >
                <RotateCcw size={13} /> Zurücksetzen
              </button>
            </div>
          </div>

          <div className="befund-sections">
            {visibleSections.map((sec) => {
              const isActive = Boolean(state.activeSections[sec.id]);
              const chosen = new Set(state.selectedPathologies[sec.id] ?? []);
              return (
                <div key={sec.id} className={`befund-section-box ${isActive ? 'active' : ''}`}>
                  <div className="befund-section-head">
                    <label className="toggle-label befund-sec-toggle">
                      <input
                        type="checkbox"
                        checked={isActive}
                        onChange={() => toggleSection(sec.id)}
                      />
                      <span>{sec.label}</span>
                    </label>
                    {isActive && chosen.size === 0 && (
                      <span className="badge badge-success">Normalbefund</span>
                    )}
                    {isActive && chosen.size > 0 && (
                      <span className="badge badge-warning">{chosen.size} Abweichung(en)</span>
                    )}
                  </div>

                  {isActive && (
                    <>
                      <div className="befund-chip-row">
                        {sec.pathologies.map((opt) => {
                          const selected = chosen.has(opt.id);
                          return (
                            <button
                              key={opt.id}
                              type="button"
                              className={`befund-chip ${selected ? 'selected' : ''}`}
                              onClick={() => togglePathology(sec.id, opt.id)}
                            >
                              {opt.label}
                            </button>
                          );
                        })}
                      </div>
                      <input
                        className="input befund-note-input"
                        placeholder={`Freie Ergänzung zu ${sec.label} (optional) …`}
                        value={state.customNotes[sec.id] ?? ''}
                        onChange={(e) =>
                          onChange({
                            ...state,
                            customNotes: {
                              ...state.customNotes,
                              [sec.id]: e.target.value,
                            },
                          })
                        }
                      />
                    </>
                  )}
                </div>
              );
            })}

            {activeDomain === 'neuro' && (
              <div className={`befund-section-box ${state.gcs.enabled ? 'active' : ''}`}>
                <div className="befund-section-head">
                  <label className="toggle-label befund-sec-toggle">
                    <input
                      type="checkbox"
                      checked={state.gcs.enabled}
                      onChange={(e) =>
                        onChange({ ...state, gcs: { ...state.gcs, enabled: e.target.checked } })
                      }
                    />
                    <span>Glasgow Coma Scale (GCS)</span>
                  </label>
                  {state.gcs.enabled && (
                    <span className={`badge ${gcsTotal >= 14 ? 'badge-success' : 'badge-warning'} mono`}>
                      GCS {gcsTotal}/15
                    </span>
                  )}
                </div>

                {state.gcs.enabled && (
                  <div className="gcs-grid">
                    <label className="vital-field">
                      <span>Augenöffnen ({state.gcs.eyes})</span>
                      <select
                        className="select"
                        value={state.gcs.eyes}
                        onChange={(e) =>
                          onChange({
                            ...state,
                            gcs: { ...state.gcs, eyes: Number(e.target.value) as 1 | 2 | 3 | 4 },
                          })
                        }
                      >
                        <option value={4}>4 – Spontan</option>
                        <option value={3}>3 – Auf Ansprache</option>
                        <option value={2}>2 – Auf Schmerzreiz</option>
                        <option value={1}>1 – Kein Öffnen</option>
                      </select>
                    </label>
                    <label className="vital-field">
                      <span>Verbale Antwort ({state.gcs.verbal})</span>
                      <select
                        className="select"
                        value={state.gcs.verbal}
                        onChange={(e) =>
                          onChange({
                            ...state,
                            gcs: {
                              ...state.gcs,
                              verbal: Number(e.target.value) as 1 | 2 | 3 | 4 | 5,
                            },
                          })
                        }
                      >
                        <option value={5}>5 – Orientiert</option>
                        <option value={4}>4 – Verwirrt</option>
                        <option value={3}>3 – Einzelne Wörter</option>
                        <option value={2}>2 – Unverständliche Laute</option>
                        <option value={1}>1 – Keine Reaktion</option>
                      </select>
                    </label>
                    <label className="vital-field">
                      <span>Motorische Antwort ({state.gcs.motor})</span>
                      <select
                        className="select"
                        value={state.gcs.motor}
                        onChange={(e) =>
                          onChange({
                            ...state,
                            gcs: {
                              ...state.gcs,
                              motor: Number(e.target.value) as 1 | 2 | 3 | 4 | 5 | 6,
                            },
                          })
                        }
                      >
                        <option value={6}>6 – Befolgt Aufforderung</option>
                        <option value={5}>5 – Gezielte Abwehr</option>
                        <option value={4}>4 – Ungezielte Abwehr</option>
                        <option value={3}>3 – Beugesynergismen</option>
                        <option value={2}>2 – Strecksynergismen</option>
                        <option value={1}>1 – Keine Reaktion</option>
                      </select>
                    </label>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Right: Live Befundomat Output */}
      <div className="letter-col">
        <div className="doc-sheet letter-output-sheet">
          <div className="doc-toolbar">
            <span className="doc-pane-label" style={{ padding: 0 }}>
              Generierter Befund (0 MB · deterministisch)
            </span>
            <div className="doc-toolbar-group">
              <button
                type="button"
                className="btn"
                onClick={() => void handleCopy()}
                disabled={!fullPreview}
              >
                {copied ? <Check size={14} /> : <Copy size={14} />}
                {copied ? 'Kopiert' : 'Kopieren'}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onApplyToTemplate(befundText, vitalsText)}
                disabled={!fullPreview}
              >
                In Schablone übernehmen <ArrowRight size={14} />
              </button>
            </div>
          </div>
          <textarea
            className="doc-textarea letter-preview-area"
            value={fullPreview}
            readOnly
            placeholder="Organsysteme links auswählen, um direkt einen widerspruchsfreien Befundtext zu erzeugen …"
            aria-label="Generierter Befundtext"
          />
        </div>
      </div>
    </div>
  );
}
