import React from "react";
import { Eye, Waves, FileSearch } from "lucide-react";
import { scoreColor } from "../../utils/risk";

const SIGNAL_ICONS = {
  "Visual AI": Eye,
  FFT: Waves,
  Provenance: FileSearch,
};

const SIGNAL_DESC = {
  "Visual AI": "Analyzes facial frames for blending, sharpness and edge artefacts.",
  FFT: "Examines frequency-domain characteristics for irregular patterns.",
  Provenance: "Examines file hash, metadata and available provenance indicators.",
};

const statusFor = (score) => {
  if (score >= 75) return "CRITICAL";
  if (score >= 50) return "ELEVATED";
  if (score >= 25) return "MINOR";
  return "NOMINAL";
};

export const EvidenceMatrix = ({ evidence }) => {
  return (
    <div className="lc-panel lc-fade-up" style={{ padding: 28 }} data-testid="evidence-matrix">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 18 }}>
        <h3 className="lc-display" style={{ fontSize: 20, color: "#fff", margin: 0 }}>Evidence Matrix</h3>
        <span className="lc-chip">Signal · Score · Finding</span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {evidence.map((e) => {
          const Icon = SIGNAL_ICONS[e.signal] || FileSearch;
          const color = scoreColor(e.score);
          return (
            <div
              key={e.signal}
              className="lc-panel"
              style={{ background: "var(--lc-panel-2)", padding: 18, display: "grid", gridTemplateColumns: "auto 1fr auto", gap: 18, alignItems: "center" }}
              data-testid={`evidence-row-${e.signal.replace(/\s+/g, "-").toLowerCase()}`}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
                <div style={{ padding: 10, borderRadius: 10, background: `${color}14`, border: `1px solid ${color}44` }}>
                  <Icon size={20} color={color} />
                </div>
                <div style={{ minWidth: 0 }}>
                  <div style={{ color: "#fff", fontWeight: 700, fontSize: 15 }}>{e.signal}</div>
                  <div style={{ color: "var(--lc-muted)", fontSize: 12 }}>{SIGNAL_DESC[e.signal]}</div>
                </div>
              </div>

              <div style={{ gridColumn: "1 / -1", order: 3, marginTop: 4 }}>
                <div style={{ color: "#cbd5e1", fontSize: 13, lineHeight: 1.5 }}>{e.finding}</div>
              </div>

              <div style={{ textAlign: "right", order: 2 }}>
                <div className="lc-display" style={{ fontSize: 28, fontWeight: 800, color }} data-testid={`evidence-score-${e.signal.replace(/\s+/g, "-").toLowerCase()}`}>
                  {Math.round(e.score)}%
                </div>
                <div style={{ fontSize: 10, letterSpacing: "0.16em", color }}>{statusFor(e.score)}</div>
                <div className="lc-bar" style={{ marginTop: 6, width: 90 }}>
                  <span style={{ width: `${Math.round(e.score)}%`, background: color }} />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default EvidenceMatrix;
