import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Printer,
  Plus,
  Edit3,
  Trash2,
  ShieldCheck,
  AlertTriangle,
  Stethoscope,
  FileText,
  ArrowDownToLine,
  RotateCcw,
  Play,
  Square,
  Power,
  AlertCircle,
} from 'lucide-react';
import type { HardwareReport } from '../engines/hardware';
import {
  createInitialBefundomatState,
  type BefundomatState,
} from '../letter/befundomatData';
import { auditLetterFacts } from '../letter/clinicalFactGuard';
import {
  extractTemplateSlots,
  loadCustomTemplates,
  parseDictationToSlotValues,
  renderTemplateLetter,
  saveCustomTemplates,
  STARTER_LETTER_TEMPLATES,
  type LetterTemplate,
} from '../letter/templateSlotParser';
import {
  SlmManager,
  type LoadedSlmMeta,
  type SlmLoadProgress,
  type SlotLoopItemResult,
  type SlotLoopStatus,
} from '../slm/slmManager';
import {
  recommendSlmForHardware,
  SLM_MODEL_ORDER,
  SLM_MODELS,
  type SlmGenerationMode,
  type SlmModelId,
} from '../slm/slmRegistry';
import { BefundomatPanel } from './BefundomatPanel';

type LetterSubMode = 'template' | 'befundomat';

interface LetterBuilderViewProps {
  /** Optional dictation handed over from the Diktat tab */
  incomingDictation: { id: number; text: string } | null;
  onConsumeIncomingDictation: () => void;
  hardware: HardwareReport | null;
}

export function LetterBuilderView({
  incomingDictation,
  onConsumeIncomingDictation,
  hardware,
}: LetterBuilderViewProps) {
  const slmRef = useRef<SlmManager | null>(null);

  const [subMode, setSubMode] = useState<LetterSubMode>('template');
  const [customTemplates, setCustomTemplates] = useState<LetterTemplate[]>(() =>
    loadCustomTemplates()
  );
  const allTemplates = useMemo(
    () => [...STARTER_LETTER_TEMPLATES, ...customTemplates],
    [customTemplates]
  );

  const [selectedTemplateId, setSelectedTemplateId] = useState<string>(
    STARTER_LETTER_TEMPLATES[0].id
  );
  const activeTemplate = useMemo(
    () => allTemplates.find((t) => t.id === selectedTemplateId) ?? STARTER_LETTER_TEMPLATES[0],
    [allTemplates, selectedTemplateId]
  );
  const slots = useMemo(() => extractTemplateSlots(activeTemplate.body), [activeTemplate.body]);

  const [slotValues, setSlotValues] = useState<Record<string, string>>({});
  const [generatedSlotValues, setGeneratedSlotValues] = useState<Record<string, string> | null>(null);
  const [slotAuditMeta, setSlotAuditMeta] = useState<Record<string, SlotLoopItemResult['mode']>>({});
  const [quickNotes, setQuickNotes] = useState('');
  const [befundomat, setBefundomat] = useState<BefundomatState>(createInitialBefundomatState);

  const [manualOutput, setManualOutput] = useState('');
  const [manualEdited, setManualEdited] = useState(false);
  const [copied, setCopied] = useState(false);

  // Local Browser SLM state
  const [selectedSlmId, setSelectedSlmId] = useState<SlmModelId>(() =>
    recommendSlmForHardware(hardware)
  );
  const [slmMode, setSlmMode] = useState<SlmGenerationMode>('draft');
  const [skipDeterministicSlots, setSkipDeterministicSlots] = useState(true);
  const [slmProgress, setSlmProgress] = useState<SlmLoadProgress>({
    status: 'idle',
    progressPct: 0,
    message: 'Nicht geladen',
  });
  const [loadedSlmMeta, setLoadedSlmMeta] = useState<LoadedSlmMeta | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [loopStatus, setLoopStatus] = useState<SlotLoopStatus | null>(null);
  const [slmError, setSlmError] = useState<string | null>(null);

  // Template editor panel state
  const [editingTemplate, setEditingTemplate] = useState<boolean>(false);
  const [draftName, setDraftName] = useState('');
  const [draftSpecialty, setDraftSpecialty] = useState('Eigene Vorlage');
  const [draftBody, setDraftBody] = useState('');
  const [editingCustomId, setEditingCustomId] = useState<string | null>(null);

  useEffect(() => {
    slmRef.current = new SlmManager();
    return () => {
      void slmRef.current?.dispose();
    };
  }, []);

  // Consume incoming dictation from the Diktat tab automatically
  useEffect(() => {
    if (!incomingDictation?.text.trim()) return;
    const distributed = parseDictationToSlotValues(incomingDictation.text, slots);
    setQuickNotes(incomingDictation.text);
    setSlotValues((prev) => ({ ...prev, ...distributed }));
    setGeneratedSlotValues(null);
    setSlotAuditMeta({});
    setManualEdited(false);
    setSubMode('template');
    onConsumeIncomingDictation();
  }, [incomingDictation, slots, onConsumeIncomingDictation]);

  const effectiveSlotValues = useMemo(() => {
    if (!generatedSlotValues) return slotValues;
    return { ...slotValues, ...generatedSlotValues };
  }, [slotValues, generatedSlotValues]);

  const assembledLetter = useMemo(
    () => renderTemplateLetter(activeTemplate.body, effectiveSlotValues),
    [activeTemplate.body, effectiveSlotValues]
  );
  const displayLetter = manualEdited ? manualOutput : assembledLetter;

  // Source text for deterministic Fact Guard audit (always compares against original user slot inputs)
  const combinedSourceText = useMemo(() => {
    const slotText = Object.values(slotValues)
      .map((v) => v.trim())
      .filter(Boolean)
      .join('\n');
    return slotText || quickNotes.trim();
  }, [quickNotes, slotValues]);

  const factReport = useMemo(() => {
    if (!combinedSourceText.trim()) return null;
    return auditLetterFacts(combinedSourceText, displayLetter);
  }, [combinedSourceText, displayLetter]);

  const hasPopulatedSlots = useMemo(
    () => slots.some((s) => (slotValues[s.key] ?? '').trim().length > 0),
    [slots, slotValues]
  );

  const isSlmLoading = slmProgress.status === 'downloading';
  const isSlmReadyForSelected =
    loadedSlmMeta?.modelId === selectedSlmId && slmProgress.status === 'ready';

  const handleLoadSlm = async (overrideId?: SlmModelId): Promise<boolean> => {
    if (!slmRef.current) return false;
    const targetId = overrideId ?? selectedSlmId;
    const spec = SLM_MODELS[targetId];
    setSlmError(null);
    setSlmProgress({
      status: 'downloading',
      progressPct: 3,
      message: `Lade ${spec.shortLabel} …`,
    });
    try {
      const meta = await slmRef.current.load(
        targetId,
        'auto',
        hardware?.recommendedWasmThreads,
        (prog) => setSlmProgress(prog)
      );
      setLoadedSlmMeta(meta);
      setSlmProgress({
        status: 'ready',
        progressPct: 100,
        message: `Bereit (${meta.actualDevice === 'webgpu' ? 'WebGPU' : 'CPU-WASM'} · ${meta.dtype})`,
      });
      return true;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setSlmError(message);
      setSlmProgress({ status: 'error', progressPct: 0, message: 'Ladefehler' });
      return false;
    }
  };

  const handleUnloadSlm = async () => {
    if (!slmRef.current) return;
    await slmRef.current.dispose();
    slmRef.current = new SlmManager();
    setLoadedSlmMeta(null);
    setLoopStatus(null);
    setSlmProgress({ status: 'idle', progressPct: 0, message: 'Nicht geladen' });
  };

  const handleRunSlmSlotLoop = async () => {
    if (!slmRef.current || !hasPopulatedSlots) return;
    setSlmError(null);

    if (!isSlmReadyForSelected) {
      const ok = await handleLoadSlm(selectedSlmId);
      if (!ok) return;
    }

    setIsGenerating(true);
    setManualEdited(false);
    setGeneratedSlotValues({});
    setSlotAuditMeta({});

    try {
      await slmRef.current.runSlotLoop({
        slots,
        slotValues,
        mode: slmMode,
        skipDeterministicSlots,
        onSlotStatus: (st) => setLoopStatus(st),
        onSlotStream: (slotKey, partial) => {
          setGeneratedSlotValues((prev) => ({ ...(prev ?? {}), [slotKey]: partial }));
        },
        onSlotComplete: (item) => {
          setGeneratedSlotValues((prev) => ({ ...(prev ?? {}), [item.slotKey]: item.text }));
          setSlotAuditMeta((prev) => ({ ...prev, [item.slotKey]: item.mode }));
        },
      });
    } catch (err) {
      setSlmError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsGenerating(false);
    }
  };

  const handleStopSlm = () => {
    slmRef.current?.interrupt();
    setIsGenerating(false);
  };

  const handleDistributeQuickNotes = () => {
    if (!quickNotes.trim()) return;
    const distributed = parseDictationToSlotValues(quickNotes, slots);
    setSlotValues((prev) => ({ ...prev, ...distributed }));
    setGeneratedSlotValues(null);
    setSlotAuditMeta({});
    setManualEdited(false);
  };

  const handleApplyBefundomat = (befundText: string, vitalsText: string) => {
    setSlotValues((prev) => {
      const next = { ...prev };
      const befundSlot = slots.find((s) => s.kind === 'befund');
      const vitalsSlot = slots.find((s) => s.kind === 'vitalwerte');
      if (befundSlot && befundText) {
        next[befundSlot.key] = befundText;
      } else if (befundText) {
        next['Befund'] = befundText;
      }
      if (vitalsSlot && vitalsText) {
        next[vitalsSlot.key] = vitalsText;
      } else if (vitalsText && befundSlot) {
        next[befundSlot.key] = [vitalsText, next[befundSlot.key]].filter(Boolean).join('\n');
      }
      return next;
    });
    setGeneratedSlotValues(null);
    setSlotAuditMeta({});
    setManualEdited(false);
    setSubMode('template');
  };

  const openNewTemplateEditor = () => {
    setEditingCustomId(null);
    setDraftName('Eigene Klinik-Schablone');
    setDraftSpecialty('Eigene Vorlage');
    setDraftBody(
      `Sehr geehrte Kolleginnen und Kollegen,\n\nwir berichten über die Behandlung Ihres Patienten.\n\nDiagnosen:\n[Diagnosen]\n\nAnamnese:\n[Anamnese]\n\nBefund:\n[Befund]\n\nTherapie und Verlauf:\n[Verlauf]\n\nMedikation:\n[Medikation]\n\nProcedere:\n[Procedere]\n\nMit freundlichen Grüßen`
    );
    setEditingTemplate(true);
  };

  const openEditCurrentTemplate = () => {
    if (activeTemplate.isCustom) {
      setEditingCustomId(activeTemplate.id);
      setDraftName(activeTemplate.name);
      setDraftSpecialty(activeTemplate.specialty);
      setDraftBody(activeTemplate.body);
    } else {
      setEditingCustomId(null);
      setDraftName(`${activeTemplate.name} (Angepasst)`);
      setDraftSpecialty(activeTemplate.specialty);
      setDraftBody(activeTemplate.body);
    }
    setEditingTemplate(true);
  };

  const handleSaveTemplate = () => {
    const name = draftName.trim();
    const body = draftBody.trim();
    if (!name || !body) return;

    const id = editingCustomId ?? `custom-${Date.now()}`;
    const updated: LetterTemplate = {
      id,
      name,
      specialty: draftSpecialty.trim() || 'Eigene Vorlage',
      isCustom: true,
      body,
    };

    const nextList = editingCustomId
      ? customTemplates.map((t) => (t.id === editingCustomId ? updated : t))
      : [...customTemplates, updated];

    setCustomTemplates(nextList);
    saveCustomTemplates(nextList);
    setSelectedTemplateId(id);
    setEditingTemplate(false);
    setGeneratedSlotValues(null);
    setSlotAuditMeta({});
    setManualEdited(false);
  };

  const handleDeleteCustomTemplate = () => {
    if (!activeTemplate.isCustom) return;
    const nextList = customTemplates.filter((t) => t.id !== activeTemplate.id);
    setCustomTemplates(nextList);
    saveCustomTemplates(nextList);
    setSelectedTemplateId(STARTER_LETTER_TEMPLATES[0].id);
  };

  const handleCopyLetter = async () => {
    if (!displayLetter) return;
    try {
      await navigator.clipboard.writeText(displayLetter);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownload = (ext: 'txt' | 'md') => {
    if (!displayLetter) return;
    const blob = new Blob([displayLetter], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `arztbrief-${new Date().toISOString().slice(0, 10)}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleClearFields = () => {
    setSlotValues({});
    setGeneratedSlotValues(null);
    setSlotAuditMeta({});
    setQuickNotes('');
    setManualOutput('');
    setManualEdited(false);
    setLoopStatus(null);
  };

  const slmStatusText = useMemo(() => {
    if (isGenerating && loopStatus) {
      const action =
        loopStatus.phase === 'repairing'
          ? 'Fakten-Korrektur'
          : loopStatus.phase === 'skipped'
            ? 'Fix übernommen'
            : 'Formuliere';
      const tps = loopStatus.tokensPerSec ? ` · ${loopStatus.tokensPerSec} Tok/s` : '';
      return `${action} (${loopStatus.index}/${loopStatus.total}): ${loopStatus.slotKey}${tps}`;
    }
    if (isSlmLoading) return slmProgress.message;
    if (isSlmReadyForSelected) return slmProgress.message;
    return 'Optional · 100 % lokal';
  }, [isGenerating, loopStatus, isSlmLoading, isSlmReadyForSelected, slmProgress.message]);

  return (
    <div className="studio-shell">
      {/* Top Mode & Template Bar */}
      <div className="control-strip no-print">
        <div className="model-segmented" role="tablist" aria-label="Arztbrief-Werkzeug">
          <button
            type="button"
            role="tab"
            aria-selected={subMode === 'template'}
            className={`model-seg-btn ${subMode === 'template' ? 'active' : ''}`}
            onClick={() => setSubMode('template')}
          >
            <FileText size={13} /> Schablone ausfüllen
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subMode === 'befundomat'}
            className={`model-seg-btn ${subMode === 'befundomat' ? 'active' : ''}`}
            onClick={() => setSubMode('befundomat')}
          >
            <Stethoscope size={13} /> Mini-Befundomat
          </button>
        </div>

        {subMode === 'template' && (
          <div className="control-right">
            <select
              className="select"
              aria-label="Arztbrief-Schablone auswählen"
              value={activeTemplate.id}
              onChange={(e) => {
                setSelectedTemplateId(e.target.value);
                setGeneratedSlotValues(null);
                setSlotAuditMeta({});
                setManualEdited(false);
              }}
            >
              <optgroup label="Starter-Schablonen">
                {STARTER_LETTER_TEMPLATES.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </optgroup>
              {customTemplates.length > 0 && (
                <optgroup label="Eigene Schablonen">
                  {customTemplates.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>

            <button type="button" className="btn" onClick={openEditCurrentTemplate}>
              <Edit3 size={13} /> Anpassen
            </button>
            <button type="button" className="btn btn-soft" onClick={openNewTemplateEditor}>
              <Plus size={13} /> Eigene Schablone
            </button>
            {activeTemplate.isCustom && (
              <button
                type="button"
                className="btn btn-ghost"
                onClick={handleDeleteCustomTemplate}
                title="Eigene Schablone löschen"
                aria-label="Eigene Schablone löschen"
              >
                <Trash2 size={13} />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Section-by-Section Browser SLM Control Strip */}
      {subMode === 'template' && (
        <div className="control-strip slm-strip no-print">
          <div className="slm-strip-left">
            <select
              className="select"
              aria-label="Lokales Sprachmodell (SLM)"
              value={selectedSlmId}
              disabled={isSlmLoading || isGenerating}
              onChange={(e) => setSelectedSlmId(e.target.value as SlmModelId)}
            >
              {SLM_MODEL_ORDER.map((id) => (
                <option key={id} value={id}>
                  {SLM_MODELS[id].label}
                </option>
              ))}
            </select>

            <div className="model-segmented" role="radiogroup" aria-label="Formulierungsmodus">
              <button
                type="button"
                role="radio"
                aria-checked={slmMode === 'draft'}
                className={`model-seg-btn ${slmMode === 'draft' ? 'active' : ''}`}
                disabled={isGenerating}
                onClick={() => setSlmMode('draft')}
              >
                Aus Stichpunkten
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={slmMode === 'polish'}
                className={`model-seg-btn ${slmMode === 'polish' ? 'active' : ''}`}
                disabled={isGenerating}
                onClick={() => setSlmMode('polish')}
              >
                Nur glätten
              </button>
            </div>

            <label
              className="toggle-label"
              title="Befundomat-Status, Vitalparameter und Medikationstabelle bleiben unverändert (0 % Zahlenrisiko)"
            >
              <input
                type="checkbox"
                checked={skipDeterministicSlots}
                disabled={isGenerating}
                onChange={(e) => setSkipDeterministicSlots(e.target.checked)}
              />
              Befund/Medikation fix
            </label>
          </div>

          <div className="control-right">
            <span className="status-indicator">
              <span
                className={`status-dot ${
                  isGenerating || isSlmLoading
                    ? 'loading'
                    : isSlmReadyForSelected
                      ? 'ready'
                      : slmProgress.status === 'error'
                        ? 'error'
                        : ''
                }`}
              />
              <span>{slmStatusText}</span>
            </span>

            {!isGenerating ? (
              <button
                type="button"
                className="btn btn-primary"
                disabled={isSlmLoading || !hasPopulatedSlots}
                onClick={() => void handleRunSlmSlotLoop()}
              >
                <Play size={13} /> Abschnitte formulieren
              </button>
            ) : (
              <button type="button" className="btn btn-danger" onClick={handleStopSlm}>
                <Square size={12} /> Stopp
              </button>
            )}

            {loadedSlmMeta && !isGenerating && (
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => void handleUnloadSlm()}
                title="SLM aus dem Arbeitsspeicher entladen"
              >
                <Power size={13} /> Entladen
              </button>
            )}
          </div>

          {isSlmLoading && (
            <div className="progress-track" style={{ width: '100%' }}>
              <div className="progress-fill" style={{ width: `${slmProgress.progressPct}%` }} />
            </div>
          )}
        </div>
      )}

      {slmError && subMode === 'template' && (
        <div className="alert alert-danger no-print">
          <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{slmError}</div>
        </div>
      )}

      {/* Inline Custom Template Editor */}
      {subMode === 'template' && editingTemplate && (
        <div className="card template-editor-card no-print">
          <div className="card-header">
            <h3 className="card-title">
              {editingCustomId ? 'Eigene Schablone bearbeiten' : 'Neue eigene Schablone anlegen'}
            </h3>
            <span className="befund-hint">
              Platzhalter mit <code>[Anamnese]</code>, <code>[Befund]</code>, <code>[Verlauf]</code> etc. markieren · fester Rahmen bleibt unverändert
            </span>
          </div>
          <div className="template-editor-meta">
            <input
              className="input"
              style={{ flex: 2 }}
              value={draftName}
              onChange={(e) => setDraftName(e.target.value)}
              placeholder="Name der Schablone (z. B. Kardiologie Station 4B)"
            />
            <input
              className="input"
              style={{ flex: 1 }}
              value={draftSpecialty}
              onChange={(e) => setDraftSpecialty(e.target.value)}
              placeholder="Fachrichtung"
            />
          </div>
          <textarea
            className="doc-textarea template-editor-area mono"
            value={draftBody}
            onChange={(e) => setDraftBody(e.target.value)}
            placeholder="Füge hier deine eigene Arztbrief-Schablone mit [Platzhaltern] ein …"
          />
          <div className="template-editor-footer">
            <span className="befund-hint">
              Erkannte Platzhalter:{' '}
              {extractTemplateSlots(draftBody)
                .map((s) => s.token)
                .join(' · ') || 'Keine Platzhalter gefunden'}
            </span>
            <div className="doc-toolbar-group">
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => setEditingTemplate(false)}
              >
                Abbrechen
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleSaveTemplate}
                disabled={!draftName.trim() || !draftBody.trim()}
              >
                Schablone lokal speichern
              </button>
            </div>
          </div>
        </div>
      )}

      {subMode === 'befundomat' ? (
        <BefundomatPanel
          state={befundomat}
          onChange={setBefundomat}
          onApplyToTemplate={handleApplyBefundomat}
        />
      ) : (
        <div className="letter-grid">
          {/* Left Column: Quick Notes Drop-in + Slot Fields */}
          <div className="letter-col no-print">
            <div className="card quick-notes-card">
              <div className="card-header">
                <h3 className="card-title">Stichpunkte oder Diktat einfügen</h3>
                <button
                  type="button"
                  className="btn btn-soft"
                  onClick={handleDistributeQuickNotes}
                  disabled={!quickNotes.trim()}
                >
                  <ArrowDownToLine size={13} /> Auf Felder verteilen
                </button>
              </div>
              <textarea
                className="input quick-notes-area"
                rows={4}
                value={quickNotes}
                onChange={(e) => setQuickNotes(e.target.value)}
                placeholder="Stichpunkte oder vollständiges Diktat hier einfügen (z. B. Diagnosen: NSTEMI … Anamnese: … Medikation: …) und automatisch auf die Schablonen-Felder verteilen."
              />
            </div>

            <div className="card slots-card">
              <div className="card-header">
                <h3 className="card-title">Schablonen-Felder ({slots.length})</h3>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={handleClearFields}
                  disabled={Object.keys(slotValues).length === 0 && !quickNotes}
                >
                  <RotateCcw size={13} /> Leeren
                </button>
              </div>

              <div className="slot-fields-list">
                {slots.map((slot) => {
                  const auditMode = slotAuditMeta[slot.key];
                  return (
                    <div key={slot.key} className="slot-field-block">
                      <div className="slot-field-head">
                        <label htmlFor={`slot-${slot.key}`} className="slot-field-label">
                          {slot.key}
                        </label>
                        <div className="doc-toolbar-group">
                          {auditMode === 'slm' && (
                            <span className="badge badge-info">SLM</span>
                          )}
                          {auditMode === 'slm-repaired' && (
                            <span className="badge badge-success">SLM · nachgeprüft</span>
                          )}
                          {auditMode === 'fallback-original' && (
                            <span className="badge badge-warning">Original behalten</span>
                          )}
                          {auditMode === 'deterministic' && (
                            <span className="badge badge-neutral">Fix</span>
                          )}
                          {(slot.kind === 'befund' || slot.kind === 'vitalwerte') && (
                            <button
                              type="button"
                              className="btn btn-ghost slot-mini-btn"
                              onClick={() => setSubMode('befundomat')}
                            >
                              <Stethoscope size={12} /> Befundomat
                            </button>
                          )}
                          <span className="mono slot-token-tag">{slot.token}</span>
                        </div>
                      </div>
                      <textarea
                        id={`slot-${slot.key}`}
                        className="input slot-textarea"
                        rows={slot.kind === 'vitalwerte' ? 2 : 3}
                        value={slotValues[slot.key] ?? ''}
                        onChange={(e) => {
                          setSlotValues((prev) => ({ ...prev, [slot.key]: e.target.value }));
                          setGeneratedSlotValues((prev) => {
                            if (!prev) return null;
                            const next = { ...prev };
                            delete next[slot.key];
                            return next;
                          });
                          setManualEdited(false);
                        }}
                        placeholder={`${slot.key} eintragen …`}
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Right Column: Live Assembled Letter + Fact Guard */}
          <div className="letter-col">
            <div className="doc-sheet letter-output-sheet print-target">
              <div className="doc-toolbar no-print">
                <div className="doc-toolbar-group">
                  <span className="doc-pane-label" style={{ padding: 0 }}>
                    {activeTemplate.name}
                  </span>
                  {generatedSlotValues && Object.keys(generatedSlotValues).length > 0 && !isGenerating && (
                    <button
                      type="button"
                      className="btn btn-ghost slot-mini-btn"
                      onClick={() => {
                        setGeneratedSlotValues(null);
                        setSlotAuditMeta({});
                        setManualEdited(false);
                      }}
                    >
                      Original zeigen
                    </button>
                  )}
                  {manualEdited && (
                    <button
                      type="button"
                      className="btn btn-ghost slot-mini-btn"
                      onClick={() => setManualEdited(false)}
                    >
                      Aus Feldern aktualisieren
                    </button>
                  )}
                </div>
                <div className="doc-toolbar-group">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => void handleCopyLetter()}
                    disabled={!displayLetter}
                  >
                    {copied ? <Check size={14} /> : <Copy size={14} />}
                    {copied ? 'Kopiert' : 'KIS-Copy'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => handleDownload('txt')}
                    disabled={!displayLetter}
                  >
                    <Download size={14} /> .txt
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => handleDownload('md')}
                    disabled={!displayLetter}
                  >
                    .md
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => window.print()}
                    disabled={!displayLetter}
                    title="Drucken oder als PDF speichern"
                  >
                    <Printer size={14} /> Drucken
                  </button>
                </div>
              </div>

              <textarea
                className="doc-textarea letter-preview-area"
                value={displayLetter}
                onChange={(e) => {
                  setManualOutput(e.target.value);
                  setManualEdited(true);
                }}
                aria-label="Fertiger Arztbrief"
              />

              {/* Deterministic Clinical Fact-Integrity Guard Strip */}
              {factReport && (
                <div
                  className={`fact-guard-strip no-print fact-guard-${factReport.status}`}
                  role="status"
                >
                  <div className="fact-guard-head">
                    {factReport.status === 'ok' ? (
                      <>
                        <ShieldCheck size={14} />
                        <span>
                          Fakten-Wächter: Alle {factReport.checkedNumbers} Zahlen/Dosierungen,{' '}
                          {factReport.checkedDrugs} Wirkstoffe und {factReport.checkedNegations}{' '}
                          Negationen stimmen mit der Eingabe überein.
                        </span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle size={14} />
                        <span>Fakten-Wächter: Abweichung zur Eingabe erkannt – bitte prüfen</span>
                      </>
                    )}
                  </div>

                  {factReport.status !== 'ok' && (
                    <div className="fact-guard-chips">
                      {factReport.unsupportedNumbers.map((n) => (
                        <span key={`un-${n}`} className="badge badge-danger mono">
                          Unbelegte Zahl: {n}
                        </span>
                      ))}
                      {factReport.unsupportedDrugs.map((d) => (
                        <span key={`ud-${d}`} className="badge badge-danger">
                          Unbelegter Wirkstoff: {d}
                        </span>
                      ))}
                      {factReport.droppedNegations.map((neg, i) => (
                        <span key={`dn-${neg}-${i}`} className="badge badge-danger">
                          Fehlende Negation: {neg}
                        </span>
                      ))}
                      {factReport.lateralizationFlips.map((flip, i) => (
                        <span key={`lf-${i}`} className="badge badge-danger">
                          {flip}
                        </span>
                      ))}
                      {factReport.unsupportedOrgans.map((org) => (
                        <span key={`uo-${org}`} className="badge badge-danger">
                          Ungenanntes Organ ergänzt: {org}
                        </span>
                      ))}
                      {factReport.inventedEntities.map((ent) => (
                        <span key={`ie-${ent}`} className="badge badge-danger">
                          Nicht belegte Diagnose/Therapie: {ent}
                        </span>
                      ))}
                      {factReport.expansionOverflow && (
                        <span className="badge badge-danger">
                          Zu stark ausgeschmückt – bitte prüfen
                        </span>
                      )}
                      {factReport.droppedNumbers.map((n) => (
                        <span key={`drn-${n}`} className="badge badge-warning mono">
                          Weggelassene Zahl: {n}
                        </span>
                      ))}
                      {factReport.droppedDrugs.map((d) => (
                        <span key={`drd-${d}`} className="badge badge-warning">
                          Weggelassener Wirkstoff: {d}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
