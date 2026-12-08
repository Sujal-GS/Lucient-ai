import React, { useState } from "react";
import { Copy, Check, Fingerprint, FileText, HardDrive, Calendar } from "lucide-react";
import { formatBytes } from "../../utils/risk";

const HashDisplay = ({ sha256 }) => {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(sha256);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch (_) {}
  };
  return (
    <div className="lc-panel" style={{ background: "var(--lc-panel-2)", padding: 16 }} data-testid="hash-display">
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <Fingerprint size={15} color="#22d3ee" />
        <span className="lc-chip" style={{ color: "var(--lc-cyan)" }}>SHA-256 File Hash</span>
        <button
          onClick={copy}
          className="lc-btn"
          style={{ marginLeft: "auto", background: "transparent", border: "1px solid var(--lc-border)", borderRadius: 8, padding: "5px 10px", color: "var(--lc-muted)", cursor: "pointer", display: "flex", alignItems: "center", gap: 6, fontSize: 11 }}
          data-testid="copy-hash-btn"
        >
          {copied ? <Check size={13} color="#34d399" /> : <Copy size={13} />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <div className="lc-mono" style={{ color: "#e2e8f0", fontSize: 12.5, wordBreak: "break-all", lineHeight: 1.6 }} data-testid="sha256-value">
        {sha256}
      </div>
    </div>
  );
};

export const CaseMetadata = ({ caseId, file, createdAt }) => {
  const rows = [
    { icon: FileText, label: "Filename", value: file.filename },
    { icon: HardDrive, label: "File Size", value: formatBytes(file.size) },
    { icon: Calendar, label: "Analyzed", value: createdAt ? new Date(createdAt).toLocaleString() : "-" },
  ];
  return (
    <div className="lc-panel lc-fade-up" style={{ padding: 24 }} data-testid="case-metadata">
      <p className="lc-chip">Case Identifier</p>
      <div className="lc-display" style={{ fontSize: 28, color: "#fff", letterSpacing: "0.02em", margin: "4px 0 18px" }} data-testid="case-id">
        {caseId}
      </div>

      <HashDisplay sha256={file.sha256} />

      <div style={{ display: "grid", gap: 12, marginTop: 16 }}>
        {rows.map((r) => (
          <div key={r.label} style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <r.icon size={15} color="#7c8aa5" />
            <span style={{ color: "var(--lc-muted)", fontSize: 12, width: 80 }}>{r.label}</span>
            <span style={{ color: "#e2e8f0", fontSize: 13, wordBreak: "break-all" }}>{r.value}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

export default CaseMetadata;
