import { useEffect, useState } from 'react';
import { BookOpen, SlidersHorizontal, AudioLines, Moon, Sun } from 'lucide-react';
import { DictationStudio } from './components/DictationStudio';
import { HardwareDiagnostics } from './components/HardwareDiagnostics';
import { LetterBuilderView } from './components/LetterBuilderView';
import { LexiconDrawer } from './components/LexiconDrawer';
import { MethodologyView } from './components/MethodologyView';
import { ModelsHubView } from './components/ModelsHubView';
import {
  checkEdgeLocalSpeechAvailability,
  type EdgeLocalAvailabilityStatus,
} from './engines/edgeLocalSpeech';
import { inspectHardware, type HardwareReport } from './engines/hardware';
import type { ComputeDevice, EngineId, ModelSourceMode } from './engines/types';
import { loadCustomLexicon, saveCustomLexicon, type LexiconEntry } from './postprocess/medicalLexicon';
import { DEFAULT_POSTPROCESS_OPTIONS, type PostProcessOptions } from './postprocess/pipeline';

type ActiveTab = 'dictation' | 'letter' | 'methodology' | 'models';

function detectDefaultSourceMode(): ModelSourceMode {
  if (typeof window === 'undefined') return 'offline-local';
  const host = window.location.hostname;
  const isLocal = host === 'localhost' || host === '127.0.0.1' || host === '::1';
  return isLocal ? 'offline-local' : 'huggingface-hub';
}

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('dictation');
  const [selectedEngine, setSelectedEngine] = useState<EngineId>('mediform-parakeet-medical-de');
  const [sourceMode, setSourceMode] = useState<ModelSourceMode>(detectDefaultSourceMode);
  const [device, setDevice] = useState<ComputeDevice>('wasm');
  const [customModelPaths, setCustomModelPaths] = useState<Partial<Record<EngineId, string>>>({});

  const [hardware, setHardware] = useState<HardwareReport | null>(null);
  const [edgeStatus, setEdgeStatus] = useState<EdgeLocalAvailabilityStatus | null>(null);
  const [lexiconOpen, setLexiconOpen] = useState(false);
  const [diagOpen, setDiagOpen] = useState(false);
  const [incomingDictation, setIncomingDictation] = useState<{ id: number; text: string } | null>(
    null
  );
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    if (typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark') {
      return 'dark';
    }
    return 'light';
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('meddictate-theme', theme);
    } catch {
      // ignore storage restrictions
    }
  }, [theme]);

  const [postProcessOptions, setPostProcessOptions] = useState<PostProcessOptions>(() => ({
    ...DEFAULT_POSTPROCESS_OPTIONS,
    customLexicon: loadCustomLexicon(),
  }));

  useEffect(() => {
    void inspectHardware().then((report) => {
      setHardware(report);
    });
    void checkEdgeLocalSpeechAvailability().then((status) => {
      setEdgeStatus(status);
    });
  }, []);

  const handleCustomLexiconChange = (entries: LexiconEntry[]) => {
    saveCustomLexicon(entries);
    setPostProcessOptions((prev) => ({ ...prev, customLexicon: entries }));
  };

  const handleUseModelFromHub = (engineId: EngineId) => {
    setSelectedEngine(engineId);
    setActiveTab('dictation');
  };

  const handleSendDictationToLetter = (text: string) => {
    if (!text.trim()) return;
    setIncomingDictation({ id: Date.now(), text });
    setActiveTab('letter');
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <AudioLines size={16} />
          </div>
          <h1>MedDictate DE</h1>
        </div>

        <nav className="nav-tabs" aria-label="Navigation">
          <button
            className={`nav-tab ${activeTab === 'dictation' ? 'active' : ''}`}
            onClick={() => setActiveTab('dictation')}
          >
            Diktat
          </button>
          <button
            className={`nav-tab ${activeTab === 'letter' ? 'active' : ''}`}
            onClick={() => setActiveTab('letter')}
          >
            Arztbrief
          </button>
          <button
            className={`nav-tab ${activeTab === 'methodology' ? 'active' : ''}`}
            onClick={() => setActiveTab('methodology')}
          >
            Methodik
          </button>
          <button
            className={`nav-tab ${activeTab === 'models' ? 'active' : ''}`}
            onClick={() => setActiveTab('models')}
          >
            Modelle
          </button>
        </nav>

        <div className="topbar-actions">
          <button
            className="btn btn-ghost"
            onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
            aria-label={theme === 'dark' ? 'Helles Design aktivieren' : 'Dunkles Design aktivieren'}
            title={theme === 'dark' ? 'Helles Design' : 'Dunkles Design'}
          >
            {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
          </button>
          <button className="btn btn-ghost" onClick={() => setLexiconOpen(true)}>
            <BookOpen size={14} /> Lexikon
          </button>
          <button className="btn btn-ghost" onClick={() => setDiagOpen(true)}>
            <SlidersHorizontal size={14} /> System
          </button>
        </div>
      </header>

      <main className="main-content">
        {activeTab === 'dictation' && (
          <DictationStudio
            selectedEngine={selectedEngine}
            onSelectEngine={setSelectedEngine}
            sourceMode={sourceMode}
            onChangeSourceMode={setSourceMode}
            device={device}
            onChangeDevice={setDevice}
            customModelPaths={customModelPaths}
            onChangeCustomModelPath={(id, value) =>
              setCustomModelPaths((prev) => ({ ...prev, [id]: value }))
            }
            postProcessOptions={postProcessOptions}
            onChangePostProcessOptions={setPostProcessOptions}
            hardware={hardware}
            edgeStatus={edgeStatus}
            onSendToLetter={handleSendDictationToLetter}
          />
        )}

        {activeTab === 'letter' && (
          <LetterBuilderView
            incomingDictation={incomingDictation}
            onConsumeIncomingDictation={() => setIncomingDictation(null)}
            hardware={hardware}
          />
        )}

        {activeTab === 'methodology' && <MethodologyView />}

        {activeTab === 'models' && (
          <ModelsHubView
            selectedEngine={selectedEngine}
            onUseModel={handleUseModelFromHub}
          />
        )}
      </main>

      <footer className="footer-bar">
        100 % lokal im Browser &middot; Keine Datenübertragung &middot; Ärztliche Prüfung erforderlich
      </footer>

      <LexiconDrawer
        open={lexiconOpen}
        onClose={() => setLexiconOpen(false)}
        customEntries={postProcessOptions.customLexicon}
        onChangeCustomEntries={handleCustomLexiconChange}
      />

      <HardwareDiagnostics
        open={diagOpen}
        onClose={() => setDiagOpen(false)}
        hardware={hardware}
        edgeStatus={edgeStatus}
        onSelectRecommended={() => {
          if (hardware) {
            setSelectedEngine(hardware.recommendedEngine);
          }
          setDiagOpen(false);
        }}
      />
    </div>
  );
}
