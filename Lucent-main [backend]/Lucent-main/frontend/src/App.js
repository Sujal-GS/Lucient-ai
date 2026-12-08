import React, { useEffect, useState } from "react";
import "@/App.css";
import { ShieldCheck, Activity, AlertTriangle } from "lucide-react";
import { analyzeVideo, getHealth } from "@/lib/api";
import UploadZone from "@/components/lucent/UploadZone";
import AnalysisProgress from "@/components/lucent/AnalysisProgress";
import VerdictCard from "@/components/lucent/VerdictCard";
import EvidenceMatrix from "@/components/lucent/EvidenceMatrix";
import CaseMetadata from "@/components/lucent/CaseMetadata";
import ReportButton from "@/components/lucent/ReportButton";

const Header = ({ health }) => (
  <header style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "22px 0", borderBottom: "1px solid var(--lc-border)" }}>
    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
      <div style={{ padding: 9, borderRadius: 10, background: "#22d3ee14", border: "1px solid #22d3ee44" }}>
        <ShieldCheck size={22} color="#22d3ee" />
      </div>
      <div>
        <div className="lc-display" style={{ fontSize: 22, fontWeight: 900, color: "#fff", letterSpacing: "0.02em" }}>
          LUCENT<span style={{ color: "#22d3ee" }}>.AI</span>
        </div>
        <div className="lc-chip">AI-Powered Media Forensics</div>
      </div>
    </div>
    <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "var(--lc-muted)" }} data-testid="health-status">
      <Activity size={14} color={health?.status === "healthy" ? "#34d399" : "#f59e0b"} />
      <span>{health ? `System ${health.status}` : "Connecting…"}</span>
      {health?.mock_mode && (
        <span style={{ padding: "3px 8px", borderRadius: 6, background: "#f43f5e18", color: "#f43f5e", border: "1px solid #f43f5e44", letterSpacing: "0.1em" }}>
          MOCK MODE
        </span>
      )}
    </div>
  </header>
);

const ErrorMessage = ({ message, onRetry }) => (
  <div className="lc-panel lc-fade-up" style={{ padding: 28, borderColor: "#f43f5e55" }} data-testid="error-message">
    <div style={{ display: "flex", alignItems: "center", gap: 12, color: "#f43f5e" }}>
      <AlertTriangle size={22} />
      <h3 className="lc-display" style={{ margin: 0, fontSize: 18, color: "#fff" }}>Analysis Error</h3>
    </div>
    <p style={{ color: "#cbd5e1", marginTop: 12, fontSize: 14 }}>{message}</p>
    <button
      onClick={onRetry}
      className="lc-btn"
      data-testid="error-retry-btn"
      style={{ marginTop: 8, padding: "12px 22px", borderRadius: 10, border: "1px solid var(--lc-border)", background: "transparent", color: "#fff", cursor: "pointer" }}
    >
      Try Again
    </button>
  </div>
);

function App() {
  const [stage, setStage] = useState("upload"); // upload | analyzing | result | error
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [filename, setFilename] = useState("");
  const [progressDone, setProgressDone] = useState(false);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: "unreachable" }));
  }, []);

  const reset = () => {
    setStage("upload");
    setResult(null);
    setError("");
    setFilename("");
    setProgressDone(false);
  };

  const handleAnalyze = async (file) => {
    setFilename(file.name);
    setStage("analyzing");
    setProgressDone(false);
    const startedAt = Date.now();
    try {
      const data = await analyzeVideo(file);
      setResult(data);
      setProgressDone(true);
      const elapsed = Date.now() - startedAt;
      // Ensure the pipeline animation is visible for at least ~3.4s.
      setTimeout(() => setStage("result"), Math.max(600, 3400 - elapsed));
    } catch (e) {
      const detail = e?.response?.data?.detail || "Unable to complete analysis. Please try again.";
      setError(detail);
      setStage("error");
    }
  };

  return (
    <div className="lc-app">
      <div className="lc-grid-overlay" />
      <div style={{ position: "relative", zIndex: 1, maxWidth: 1080, margin: "0 auto", padding: "0 24px 80px" }}>
        <Header health={health} />

        {stage === "upload" && (
          <div style={{ marginTop: 56 }}>
            <div style={{ textAlign: "center", marginBottom: 40 }} className="lc-fade-up">
              <p className="lc-chip" style={{ color: "var(--lc-cyan)" }}>Deepfake Detection · Forensic Evidence</p>
              <h1 className="lc-display" style={{ fontSize: 52, color: "#fff", margin: "12px 0 10px", lineHeight: 1.02 }}>
                Is this video real?
              </h1>
              <p style={{ color: "var(--lc-muted)", fontSize: 15, maxWidth: 560, margin: "0 auto" }}>
                Upload a video to fuse three forensic signals — Visual AI, frequency-domain
                analysis and file provenance — into a single risk verdict.
              </p>
            </div>
            <div style={{ maxWidth: 560, margin: "0 auto" }}>
              <UploadZone onAnalyze={handleAnalyze} disabled={false} />
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 14, marginTop: 40, maxWidth: 720, marginLeft: "auto", marginRight: "auto" }}>
              {[
                ["Visual AI", "Facial artefact detection"],
                ["FFT Analysis", "Frequency-domain anomalies"],
                ["Provenance", "Hash & metadata forensics"],
              ].map(([t, d]) => (
                <div key={t} className="lc-panel" style={{ padding: 16 }}>
                  <div style={{ color: "#fff", fontWeight: 700, fontSize: 14 }}>{t}</div>
                  <div style={{ color: "var(--lc-muted)", fontSize: 12, marginTop: 4 }}>{d}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {stage === "analyzing" && (
          <div style={{ marginTop: 56, maxWidth: 620, margin: "56px auto 0" }}>
            <AnalysisProgress filename={filename} done={progressDone} />
          </div>
        )}

        {stage === "error" && (
          <div style={{ marginTop: 56, maxWidth: 620, margin: "56px auto 0" }}>
            <ErrorMessage message={error} onRetry={reset} />
          </div>
        )}

        {stage === "result" && result && (
          <div style={{ marginTop: 40, display: "grid", gap: 20 }}>
            <VerdictCard
              scores={result.scores}
              risk={result.risk}
              signalsUsed={result.analysis?.signals_used || 0}
              framesAnalyzed={result.analysis?.frames_analyzed || 0}
            />
            <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.6fr) minmax(260px, 1fr)", gap: 20, alignItems: "start" }} className="lc-result-grid">
              <EvidenceMatrix evidence={result.evidence} />
              <div style={{ display: "grid", gap: 20 }}>
                <CaseMetadata caseId={result.case_id} file={result.file} createdAt={result.created_at} />
              </div>
            </div>
            <ReportButton caseId={result.case_id} onReset={reset} />
            {result.mock && (
              <p style={{ textAlign: "center", color: "#f43f5e", fontSize: 12 }}>
                ⚠ MOCK ANALYSIS MODE — results are simulated and not real forensic findings.
              </p>
            )}
          </div>
        )}
      </div>

      <style>{`@media (max-width: 820px){ .lc-result-grid{ grid-template-columns: 1fr !important; } }`}</style>
    </div>
  );
}

export default App;
