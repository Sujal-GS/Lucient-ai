import React from "react";
import { tierMeta } from "../../utils/risk";

export const VerdictCard = ({ scores, risk, signalsUsed, framesAnalyzed }) => {
  const meta = tierMeta(risk.tier);
  const pct = Math.round(scores.final);

  return (
    <div
      className="lc-panel lc-fade-up"
      style={{ padding: 36, position: "relative", overflow: "hidden", boxShadow: `0 0 0 1px ${meta.glow}, 0 30px 80px -40px ${meta.glow}` }}
      data-testid="verdict-card"
    >
      <div style={{ position: "absolute", top: -60, right: -60, width: 220, height: 220, borderRadius: 999, background: meta.glow, filter: "blur(60px)", opacity: 0.5 }} />
      <p className="lc-chip">Final Verdict</p>
      <div style={{ display: "flex", alignItems: "flex-end", gap: 20, flexWrap: "wrap", marginTop: 12 }}>
        <div>
          <div className="lc-display" style={{ fontSize: 84, lineHeight: 0.9, color: meta.color, fontWeight: 900 }} data-testid="verdict-score">
            {pct}%
          </div>
          <div className="lc-display" style={{ fontSize: 22, color: "#fff", letterSpacing: "0.14em", marginTop: 6 }}>
            SUSPICIOUS
          </div>
        </div>
        <div style={{ marginLeft: "auto", textAlign: "right" }}>
          <div
            data-testid="verdict-tier"
            className="lc-display"
            style={{
              display: "inline-block", padding: "10px 20px", borderRadius: 999,
              border: `1px solid ${meta.color}`, color: meta.color, fontWeight: 800,
              letterSpacing: "0.12em", fontSize: 16, background: `${meta.color}12`,
            }}
          >
            {meta.label}
          </div>
          <div style={{ color: "var(--lc-muted)", fontSize: 12, marginTop: 10 }}>
            {signalsUsed} signal{signalsUsed === 1 ? "" : "s"} fused · {framesAnalyzed} frames analyzed
          </div>
        </div>
      </div>

      <div className="lc-bar" style={{ marginTop: 26 }}>
        <span style={{ width: `${pct}%`, background: `linear-gradient(90deg, #22d3ee, ${meta.color})` }} />
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 8, fontSize: 11, color: "var(--lc-muted)" }}>
        <span>0 · AUTHENTIC</span>
        <span>25</span>
        <span>50</span>
        <span>75</span>
        <span>100 · MANIPULATED</span>
      </div>
    </div>
  );
};

export default VerdictCard;
