import { useState } from 'react';
import { BookOpen, Plus, Trash2, Download, Upload, X } from 'lucide-react';
import { getDefaultLexicon, type LexiconEntry } from '../postprocess/medicalLexicon';

interface LexiconDrawerProps {
  open: boolean;
  onClose: () => void;
  customEntries: LexiconEntry[];
  onChangeCustomEntries: (entries: LexiconEntry[]) => void;
}

export function LexiconDrawer({
  open,
  onClose,
  customEntries,
  onChangeCustomEntries,
}: LexiconDrawerProps) {
  const [wrong, setWrong] = useState('');
  const [correct, setCorrect] = useState('');
  const [category, setCategory] = useState('Abteilung');
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const defaultEntries = getDefaultLexicon();

  const handleAdd = () => {
    if (!wrong.trim() || !correct.trim()) {
      setError('Bitte sowohl Fehl-Schreibung als auch Ziel-Begriff eingeben.');
      return;
    }
    setError(null);
    onChangeCustomEntries([
      { wrong: wrong.trim(), correct: correct.trim(), category: category.trim() || 'Eigene' },
      ...customEntries,
    ]);
    setWrong('');
    setCorrect('');
  };

  const handleExport = () => {
    const blob = new Blob([JSON.stringify(customEntries, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'meddictate-klinik-lexikon.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImport = async (file: File | undefined) => {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const list = Array.isArray(parsed) ? parsed : parsed?.entries;
      if (!Array.isArray(list)) throw new Error('Erwartet JSON-Array oder { entries: [...] }.');
      const valid = list.filter(
        (item): item is LexiconEntry =>
          typeof item?.wrong === 'string' && typeof item?.correct === 'string'
      );
      onChangeCustomEntries(valid);
      setError(null);
    } catch (err) {
      setError(`Import fehlgeschlagen: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">
            <BookOpen size={18} /> Klinik-Fachlexikon
          </h2>
          <button className="btn" onClick={onClose} aria-label="Schließen">
            <X size={16} />
          </button>
        </div>

        <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
          Eigene Ersetzungsregeln werden ausschließlich lokal im Browser (<code className="mono">localStorage</code>)
          gespeichert und können als JSON im Team geteilt werden.
        </p>

        <div className="card" style={{ padding: '0.85rem' }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem', marginBottom: '0.5rem' }}>
            <input
              className="input"
              placeholder="Fehl-Erkennung (z. B. Apixa Bahn)"
              value={wrong}
              onChange={(e) => setWrong(e.target.value)}
            />
            <input
              className="input"
              placeholder="Korrekt (z. B. Apixaban)"
              value={correct}
              onChange={(e) => setCorrect(e.target.value)}
            />
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <input
              className="input"
              style={{ maxWidth: 160 }}
              placeholder="Kategorie"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            />
            <button className="btn btn-primary" onClick={handleAdd}>
              <Plus size={15} /> Regel hinzufügen
            </button>
          </div>
          {error && <div className="alert alert-danger" style={{ marginTop: 8 }}>{error}</div>}
        </div>

        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <button className="btn" onClick={handleExport} disabled={customEntries.length === 0}>
            <Download size={15} /> Eigene Regeln exportieren
          </button>
          <label className="btn" style={{ cursor: 'pointer' }}>
            <Upload size={15} /> JSON importieren
            <input
              type="file"
              accept=".json"
              style={{ display: 'none' }}
              onChange={(e) => void handleImport(e.target.files?.[0])}
            />
          </label>
        </div>

        <div>
          <h3 style={{ fontSize: '0.86rem', margin: '0 0 0.45rem 0' }}>
            Eigene Klinik-Regeln ({customEntries.length})
          </h3>
          {customEntries.length === 0 ? (
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0 }}>
              Noch keine eigenen Regeln angelegt.
            </p>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Erkannt</th>
                  <th>Korrigiert</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {customEntries.map((entry, idx) => (
                  <tr key={`${entry.wrong}-${idx}`}>
                    <td className="mono">{entry.wrong}</td>
                    <td className="mono" style={{ fontWeight: 600 }}>{entry.correct}</td>
                    <td>
                      <button
                        className="btn"
                        style={{ padding: '0.25rem 0.45rem' }}
                        onClick={() =>
                          onChangeCustomEntries(customEntries.filter((_, i) => i !== idx))
                        }
                        aria-label="Löschen"
                      >
                        <Trash2 size={14} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div>
          <h3 style={{ fontSize: '0.86rem', margin: '0 0 0.45rem 0' }}>
            Integriertes Basis-Kliniklexikon ({defaultEntries.length} Einträge)
          </h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>Fehl-Erkennung</th>
                <th>Korrekt</th>
                <th>Bereich</th>
              </tr>
            </thead>
            <tbody>
              {defaultEntries.map((entry) => (
                <tr key={entry.wrong}>
                  <td className="mono">{entry.wrong}</td>
                  <td className="mono" style={{ fontWeight: 600 }}>{entry.correct}</td>
                  <td><span className="badge badge-neutral">{entry.category}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
