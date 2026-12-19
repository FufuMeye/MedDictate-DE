export function MethodologyView() {
  return (
    <div className="doc-page">
      <header className="doc-page-header">
        <h2>Methodik</h2>
        <p className="doc-lead">
          Architektur, Trainingsdaten, Sicherheitsmechanismen und Evaluation von MedDictate DE für
          die lokale klinische Spracherkennung im Browser.
        </p>
      </header>

      <section className="card doc-section">
        <h3>1. Lokale Browser-Architektur &amp; Datenschutz</h3>
        <p>
          Die gesamte Signalverarbeitung und Spracherkennung läuft ausschließlich lokal im Browser
          des Endgeräts. Weder Mikrofon-Audio noch transkribierte Befundtexte verlassen den Rechner
          (DSGVO-konform, geeignet für Umgebungen nach &sect;&nbsp;203 StGB).
        </p>
        <div className="method-grid">
          <div className="method-tile">
            <div className="method-tile-label">Audio-Erfassung</div>
            <div className="method-tile-body">
              Dediziertes <code>AudioWorklet</code> mit 80-Hz-Hochpassfilter gegen Lüfter- und
              Netzbrummen, Anti-Aliasing-Downsampling auf 16&nbsp;kHz Mono sowie sanfter
              Sprach-Peak-Normalisierung.
            </div>
          </div>
          <div className="method-tile">
            <div className="method-tile-label">Variable-Length-Inferenz</div>
            <div className="method-tile-body">
              FastConformer-Encoder (TDT / RNNT) verarbeiten variable Satzlängen ohne das
              30-Sekunden-Padding von Whisper. Die Inferenz läuft über{' '}
              <code>onnxruntime-web</code> (WASM SIMD, Multi-Threading via COOP/COEP) im Web Worker.
            </div>
          </div>
          <div className="method-tile">
            <div className="method-tile-label">Quantisierung für Klinik-CPUs</div>
            <div className="method-tile-body">
              Gezielte <code>MatMul</code>-only-INT8-Quantisierung erhält Faltungsschichten in FP32
              und reduziert den Speicherbedarf auf 149&nbsp;MB bzw. 707&nbsp;MB bei 20- bis
              60-facher Echtzeitgeschwindigkeit auf Standard-CPUs.
            </div>
          </div>
        </div>
      </section>

      <section className="card doc-section">
        <h3>2. Trainingsdaten &amp; Domänen-Finetuning</h3>
        <p>
          Statt eines allgemeinen mehrsprachigen Modells bilden deutschsprachige
          FastConformer-Checkpoints die Basis (<code>primeline/parakeet-primeline</code> mit 627M
          Parametern sowie <code>nvidia/stt_de_fastconformer_hybrid_large_pc</code> mit 115M
          Parametern). Beide Modelle wurden auf einem balancierten 50-Stunden-Korpus feinjustiert:
        </p>
        <ul className="doc-list">
          <li>
            <strong>Echte deutsche medizinische Sprache:</strong> Trainings-Split aus{' '}
            <code>MultiMed-DE</code> sowie klinische Sätze aus <code>GermSyntMedASR</code>.
          </li>
          <li>
            <strong>Vollständige Arzneistoff-Abdeckung (651 Wirkstoffe):</strong> Alle 651
            Arzneistoffe der deutschen IMPP-M2-Liste wurden in realitätsnahen Dosierungs- und
            Verordnungssätzen über 30 reale deutsche Sprecherprofile (<code>Qwen3-TTS</code>, 2.169
            Clips / 5,33&nbsp;h) eingesprochen.
          </li>
          <li>
            <strong>Allgemeindeutscher Anker:</strong> Einbindung realer Sprecher aus{' '}
            <code>FLEURS-DE</code> verhindert Domänen-Overfitting und erhält die allgemeine
            deutsche Sprachqualität (6,6&nbsp;% FLEURS-WER).
          </li>
          <li>
            <strong>Ziffern-Strategie:</strong> Parakeet 627M nutzt ein 8.192-Token-Vokabular mit
            nativen Ziffern. Für FastConformer 115M (1.024 Tokens ohne Ziffern) wurden alle Zahlen
            vor dem Training verlustfrei in deutsche Zahlwörter überführt (0&nbsp;%{' '}
            <code>&lt;unk&gt;</code>-Rate).
          </li>
        </ul>
      </section>

      <section className="card doc-section">
        <h3>3. Klinisches Post-Processing &amp; Patientensicherheit</h3>
        <p>
          Das nachgelagerte Post-Processing arbeitet strikt deterministisch im Browser (&lt;2&nbsp;ms
          pro Segment) und trennt zwischen sicherer Formatierung und prüfpflichtigen Vorschlägen:
        </p>
        <ul className="doc-list">
          <li>
            <strong>Deutsches klinisches ITN:</strong> Standardisiert Vitalwerte (
            <code>RR 135/85 mmHg</code>, <code>HF 72/min</code>, <code>SpO2 98 %</code>,{' '}
            <code>38,4 °C</code>), SI-Einheiten (<code>mg/dl</code>, <code>µg</code>),
            Einnahmeschemata (<code>1-0-1</code>) und Kombinationspräparate (
            <code>Piperacillin/Tazobactam</code>).
          </li>
          <li>
            <strong>OOV-geschützte Fachbegriff-Orthografie:</strong> Griechisch-lateinische
            Morphem- und phonetische Abgleichregeln gegen 4.833 offizielle BfArM-Begriffe
            (ICD-10-GM &amp; OPS) greifen ausschließlich bei Nicht-Wörtern ein; ein
            18.127-Wörter-Schutzwörterbuch verhindert Fehlkorrekturen normaler deutscher Wörter.
          </li>
          <li>
            <strong>Harte LASA-Sperre (AMK/ISMP):</strong> Verwechslungsgefährdete Wirkstoffpaare
            (z.&nbsp;B. <em>Cefotaxim/Cefuroxim</em>, <em>Metamizol/Metoprolol</em>) und kurze
            Wörter unter 8 Zeichen werden niemals stillschweigend ersetzt.
          </li>
          <li>
            <strong>Konfidenz-Prüfleiste &amp; Rohtext-Transparenz:</strong> Beide Worker
            berechnen akustische Wort-Konfidenzen. Unsichere Begriffe und LASA-Kandidaten erscheinen
            als 1-Klick-Prüfvorschläge; der unveränderte Rohtext bleibt jederzeit einsehbar.
          </li>
        </ul>
      </section>

      <section className="card doc-section">
        <h3>4. Evaluation (MedASR-Bench-DE)</h3>
        <p>
          Alle Modelle wurden unter identischen Bedingungen (vollständige Browser-Pipeline:
          80-Hz-Hochpassfilter, Peak-Normalisierung, Greedy-Decoding, deutsches ITN,
          OOV-18k/BfArM-4.8k-Orthografie und harte LASA-Sperre) über drei unabhängige Säulen mit
          insgesamt 139 realen menschlichen Aufnahmen geprüft: 60 ungesehene klinische Test-Clips aus{' '}
          <code>MultiMed-DE</code>, 37 Sprecher aus <code>FLEURS-DE</code> sowie 42 kuratierte
          ärztliche Gold-Set-Diktate (Wirkstoffe, Dosierungen, Vitalwerte, Negationen, Langbefunde
          und Stille).
        </p>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Modell (ONNX INT8 · Pre- + Post-Processing)</th>
                <th>Größe</th>
                <th>MultiMed WER</th>
                <th>MultiMed Med-Recall</th>
                <th>MultiMed Negation</th>
                <th>FLEURS WER</th>
                <th>Gold-Set WER / CER</th>
                <th>Gold-Set Med-Recall</th>
                <th>Dosierung</th>
                <th>LASA</th>
                <th>Stille</th>
              </tr>
            </thead>
            <tbody>
              <tr className="row-highlight">
                <td>
                  <strong>Med-Parakeet 627M DE</strong>
                </td>
                <td className="mono">707 MB</td>
                <td className="mono">
                  <strong>7,5 %</strong>
                </td>
                <td className="mono">
                  <strong>94,4 %</strong>
                </td>
                <td className="mono">
                  <strong>100,0 %</strong>
                </td>
                <td className="mono">
                  <strong>6,4 %</strong>
                </td>
                <td className="mono">
                  <strong>19,4 % / 8,0 %</strong>
                </td>
                <td className="mono">
                  <strong>66,4 %</strong>
                </td>
                <td className="mono">
                  <strong>90,9 %</strong>
                </td>
                <td className="mono">0</td>
                <td className="mono">0,0 %</td>
              </tr>
              <tr>
                <td>Med-FastConformer 115M DE</td>
                <td className="mono">149 MB</td>
                <td className="mono">14,5 %</td>
                <td className="mono">82,2 %</td>
                <td className="mono">89,3 %</td>
                <td className="mono">10,4 %</td>
                <td className="mono">65,4 % / 46,7 %</td>
                <td className="mono">36,9 %</td>
                <td className="mono">31,8 %</td>
                <td className="mono">0</td>
                <td className="mono">0,0 %</td>
              </tr>
              <tr className="row-muted">
                <td>Referenz: Mediform Parakeet DE (vorher)</td>
                <td className="mono">933 MB</td>
                <td className="mono">43,9 %</td>
                <td className="mono">53,3 %</td>
                <td className="mono">67,9 %</td>
                <td className="mono">6,1 %</td>
                <td className="mono">44,9 % / 27,2 %</td>
                <td className="mono">49,2 %</td>
                <td className="mono">45,5 %</td>
                <td className="mono">0</td>
                <td className="mono">0,0 %</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h4 className="doc-subheading">Ablation: Wirkung von Audio-Pre- und Post-Processing (Med-Parakeet 627M DE)</h4>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Pipeline-Stufe</th>
                <th>MultiMed WER</th>
                <th>MultiMed Med-Recall</th>
                <th>FLEURS WER</th>
                <th>Gold-Set WER / CER</th>
                <th>Gold-Set Med-Recall</th>
                <th>Dosierung</th>
                <th>LASA</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>1. Roh (ohne Pre-, ohne Post-Processing)</td>
                <td className="mono">7,1 %</td>
                <td className="mono">93,5 %</td>
                <td className="mono">6,5 %</td>
                <td className="mono">27,1 % / 11,6 %</td>
                <td className="mono">48,4 %</td>
                <td className="mono">84,8 %</td>
                <td className="mono">0</td>
              </tr>
              <tr>
                <td>2. Nur Audio-Preprocessing (80 Hz HPF + Peak-Norm.)</td>
                <td className="mono">7,2 %</td>
                <td className="mono">93,5 %</td>
                <td className="mono">6,3 %</td>
                <td className="mono">26,5 % / 11,1 %</td>
                <td className="mono">47,5 %</td>
                <td className="mono">84,8 %</td>
                <td className="mono">0</td>
              </tr>
              <tr>
                <td>3. Nur Post-Processing (ITN + OOV/BfArM + LASA)</td>
                <td className="mono">7,4 %</td>
                <td className="mono">93,5 %</td>
                <td className="mono">6,6 %</td>
                <td className="mono">19,8 % / 7,8 %</td>
                <td className="mono">64,8 %</td>
                <td className="mono">92,4 %</td>
                <td className="mono">0</td>
              </tr>
              <tr className="row-highlight">
                <td>
                  <strong>4. Vollständig (Pre- + Post-Processing)</strong>
                </td>
                <td className="mono">7,5 %</td>
                <td className="mono">
                  <strong>94,4 %</strong>
                </td>
                <td className="mono">
                  <strong>6,4 %</strong>
                </td>
                <td className="mono">
                  <strong>19,4 % / 8,0 %</strong>
                </td>
                <td className="mono">
                  <strong>66,4 %</strong>
                </td>
                <td className="mono">90,9 %</td>
                <td className="mono">0</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="doc-footnote">
          Geschwindigkeit auf lokaler CPU (ONNX Runtime): RTF 0,045 (~22x Echtzeit) für Med-Parakeet
          627M DE bzw. RTF 0,017–0,036 (~30–60x Echtzeit) für Med-FastConformer 115M DE. Alle
          Modelle und der Arzneistoff-Datensatz stehen unter <strong>CC-BY-NC-4.0</strong> (nicht-kommerziell).
        </p>
      </section>

      <section className="card doc-section">
        <h3>5. Arztbrief-Assistent, Mini-Befundomat &amp; Lokal-SLM</h3>
        <p>
          Der integrierte Arztbrief-Bereich kombiniert frei editierbare Klinik-Schablonen (
          <code>[Platzhalter]</code>), einen deterministischen Mini-Befundomat (Innere Medizin,
          Neurostatus inkl. GCS 3–15, Chirurgie/Wundstatus, Vitalparameter) und ein feingetuntes
          Browser-SLM (<code>Med-Arztbrief LFM2.5 1.2B DE</code>, ONNX Q4/Q4F16 über{' '}
          <code>@huggingface/transformers</code> v4).
        </p>
        <ul className="doc-list">
          <li>
            <strong>Section-by-Section Slot-Schleife:</strong> Das SLM verarbeitet jeden
            Abschnitt (Anamnese, Befund, Verlauf, Procedere) isoliert mit frischem KV-Cache. Feste
            Schablonentexte bleiben zu 100&nbsp;% unangetastet; Befundomat- und Medikationsblöcke
            können wahlweise deterministisch geschützt werden.
          </li>
          <li>
            <strong>1:1-Destillation &amp; Teilbefund-Training:</strong> Um Zahlenverlust und
            Organ-Halluzinationen auszuschließen, wurden saubere deutsche Arztbrief-Abschnitte per
            1:1-Reverse-Back-Translation mit bidirektionalem Fakten-Wächter (100&nbsp;% Zahlen- und
            Negations-Deckung) sowie 226 Teilbefund-Slices (2–3 Organsysteme) aufbereitet und per
            LoRA (<code>r=16</code>, <code>completion_only_loss</code>) ohne Catastrophic Forgetting
            trainiert.
          </li>
          <li>
            <strong>Deterministischer Fakten-Wächter (&lt;2&nbsp;ms):</strong> Prüft jede
            SLM-Ausgabe sofort im Browser auf erfundene/fehlende Zahlen, Negationen, IMPP-651-Wirkstoffe,
            Seitenverwechslungen (<code>rechts &harr; links</code>) und ungenannte Organ-Normalbefunde
            inkl. automatischer 1-Pass-Reparatur und sicherem Original-Fallback.
          </li>
        </ul>

        <h4 className="doc-subheading">SLM-Evaluation (Sauberer 1:1 Gold-Holdout &amp; 10 Klinik-/Befund-Stresstests)</h4>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Arztbrief-SLM</th>
                <th>Größe (Q4)</th>
                <th>Gold Zahlen-Erhalt</th>
                <th>Gold Stil-F1</th>
                <th>Stress Halluz.</th>
                <th>Stress Zahlen</th>
                <th>Organ-Halluz.</th>
                <th>Seitenfehler</th>
              </tr>
            </thead>
            <tbody>
              <tr className="row-highlight">
                <td>
                  <strong>Med-Arztbrief LFM2.5 1.2B DE (v2 LoRA)</strong>
                </td>
                <td className="mono">799 MB</td>
                <td className="mono">
                  <strong>84,5 %</strong>
                </td>
                <td className="mono">
                  <strong>49,4 %</strong>
                </td>
                <td className="mono">
                  <strong>0,0 %</strong>
                </td>
                <td className="mono">
                  <strong>95,5 %</strong>
                </td>
                <td className="mono">0</td>
                <td className="mono">0</td>
              </tr>
              <tr>
                <td>Med-Arztbrief Qwen3 0.6B DE (v2 LoRA)</td>
                <td className="mono">~480 MB</td>
                <td className="mono">86,3 %</td>
                <td className="mono">49,3 %</td>
                <td className="mono">0,0 %</td>
                <td className="mono">93,2 %</td>
                <td className="mono">0</td>
                <td className="mono">0</td>
              </tr>
              <tr className="row-muted">
                <td>Basis: LFM2.5 1.2B Instruct (untrainiert)</td>
                <td className="mono">725 MB</td>
                <td className="mono">55,9 %</td>
                <td className="mono">33,4 %</td>
                <td className="mono">20,0 %</td>
                <td className="mono">75,0 %</td>
                <td className="mono">0</td>
                <td className="mono">0</td>
              </tr>
              <tr className="row-muted">
                <td>Basis: Qwen3 0.6B (untrainiert)</td>
                <td className="mono">543 MB</td>
                <td className="mono">44,1 %</td>
                <td className="mono">31,7 %</td>
                <td className="mono">0,0 %</td>
                <td className="mono">63,6 %</td>
                <td className="mono">0</td>
                <td className="mono">0</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
