import React, { useEffect, useState } from "react";
import { Check, Loader2 } from "lucide-react";

const STEPS = [
  { key: "received", label: "File Received", detail: "Upload complete · SHA-256 computed" },
  { key: "extracted", label: "Evidence Extracted", detail: "Frames sampled · metadata parsed" },
  { key: "analyzed", label: "Signals Analyzed", detail: "Visual AI · FFT · Provenance" },
  { key: "fused", label: "Risk Score Fused", detail: "Weighted evidence fusion" },
];

export const AnalysisProgress = ({ filename, done }) => {
  const [active, setActive] = useState(0);

  useEffect(() => {
    if (done) {
      setActive(STEPS.length);
      return;
    }
    const t = setInterval(() => {
      setActive((a) => Math.min(a + 1, STEPS.length - 1));
    }, 850);
    return () => clearInterval(t);
  }, [done]);

  return (
    <div className="lc-panel lc-panel-glow lc-scanline lc-fade-up" style={{ padding: 36 }} data-testid="analysis-progress">
      <p className="lc-chip" style={{ color: "var(--lc-cyan)" }}>● Live Forensic Pipeline</p>
      <h2 className="lc-display" style={{ fontSize: 30, color: "#fff", margin: "8px 0 4px" }}>
        Analyzing Video
      </h2>
      <p style={{ color: "var(--lc-muted)", fontSize: 13, marginBottom: 28, wordBreak: "break-all" }}>{filename}</p>

      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        {STEPS.map((s, i) => {
          const complete = i < active || done;
          const current = i === active && !done;
          return (
            <div key={s.key} style={{ display: "flex", gap: 16, alignItems: "flex-start" }} data-testid={`timeline-step-${s.key}`}>
              <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
                <div style={{
                  width: 34, height: 34, borderRadius: 999, display: "flex", alignItems: "center", justifyContent: "center",
                  border: `1px solid ${complete ? "#34d399" : current ? "#22d3ee" : "#1e293b"}`,
                  background: complete ? "#34d39916" : current ? "#22d3ee16" : "#0b1220",
                  transition: "all 0.3s ease",
                }}>
                  {complete ? <Check size={16} color="#34d399" />
                    : current ? <Loader2 size={16} color="#22d3ee" className="lc-pulse-dot" />
                    : <span style={{ width: 6, height: 6, borderRadius: 999, background: "#334155" }} />}
                </div>
                {i < STEPS.length - 1 && (
                  <div style={{ width: 1, height: 26, background: complete ? "#34d39955" : "#1e293b" }} />
                )}
              </div>
              <div style={{ paddingTop: 4 }}>
                <div style={{ color: complete || current ? "#fff" : "var(--lc-muted)", fontWeight: 600, fontSize: 14 }}>
                  {s.label}
                </div>
                <div style={{ color: "var(--lc-muted)", fontSize: 12 }}>{s.detail}</div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default AnalysisProgress;
