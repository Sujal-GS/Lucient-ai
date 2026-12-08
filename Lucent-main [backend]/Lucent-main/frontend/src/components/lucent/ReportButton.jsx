import React from "react";
import { Download, RotateCcw } from "lucide-react";
import { reportUrl } from "../../lib/api";

export const ReportButton = ({ caseId, onReset }) => {
  return (
    <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
      <a
        href={reportUrl(caseId)}
        target="_blank"
        rel="noopener noreferrer"
        download
        className="lc-btn"
        data-testid="download-report-btn"
        style={{
          flex: 1, minWidth: 200, textDecoration: "none", display: "flex", alignItems: "center",
          justifyContent: "center", gap: 10, padding: "15px", borderRadius: 12,
          fontFamily: "Archivo, sans-serif", fontWeight: 800, letterSpacing: "0.06em", fontSize: 14,
          color: "#04121a", background: "linear-gradient(90deg, #22d3ee, #34d399)",
          boxShadow: "0 14px 40px -16px #22d3ee",
        }}
      >
        <Download size={18} /> DOWNLOAD PDF REPORT
      </a>
      <button
        onClick={onReset}
        className="lc-btn"
        data-testid="new-analysis-btn"
        style={{
          display: "flex", alignItems: "center", justifyContent: "center", gap: 8, padding: "15px 22px",
          borderRadius: 12, border: "1px solid var(--lc-border)", background: "transparent",
          color: "#e2e8f0", cursor: "pointer", fontFamily: "Archivo, sans-serif", fontWeight: 700, fontSize: 14,
        }}
      >
        <RotateCcw size={16} /> New Analysis
      </button>
    </div>
  );
};

export default ReportButton;
