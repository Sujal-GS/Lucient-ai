import React, { useCallback, useRef, useState } from "react";
import { UploadCloud, FileVideo, ShieldAlert, X } from "lucide-react";
import { formatBytes } from "../../utils/risk";

const ACCEPT = ".mp4,.mov,.avi,.mkv,.webm,.m4v";
const MAX_MB = 150;

export const UploadZone = ({ onAnalyze, disabled }) => {
  const [drag, setDrag] = useState(false);
  const [file, setFile] = useState(null);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  const validate = (f) => {
    const ext = f.name.split(".").pop().toLowerCase();
    if (!ACCEPT.includes(ext)) {
      setError(`Unsupported format ".${ext}". Supported: MP4, MOV, AVI, MKV, WEBM, M4V.`);
      return false;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`File exceeds the ${MAX_MB} MB limit.`);
      return false;
    }
    setError("");
    return true;
  };

  const pick = (f) => {
    if (f && validate(f)) setFile(f);
  };

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDrag(false);
    if (disabled) return;
    const f = e.dataTransfer.files?.[0];
    pick(f);
  }, [disabled]);

  return (
    <div className="lc-fade-up" data-testid="upload-zone">
      <div
        className={`lc-drop lc-panel ${drag ? "drag" : ""}`}
        style={{ padding: "48px 32px", cursor: disabled ? "not-allowed" : "pointer", textAlign: "center" }}
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
        onClick={() => !disabled && !file && inputRef.current?.click()}
        data-testid="upload-dropzone"
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          className="hidden"
          style={{ display: "none" }}
          onChange={(e) => pick(e.target.files?.[0])}
          data-testid="upload-file-input"
        />
        {!file ? (
          <>
            <div style={{ display: "flex", justifyContent: "center", marginBottom: 18 }}>
              <div style={{ padding: 18, borderRadius: 16, background: "#22d3ee12", border: "1px solid #22d3ee44" }}>
                <UploadCloud size={38} color="#22d3ee" />
              </div>
            </div>
            <h3 className="lc-display" style={{ fontSize: 24, margin: "6px 0", color: "#fff" }}>
              Drop a video here
            </h3>
            <p style={{ color: "var(--lc-muted)", margin: "4px 0 18px", fontSize: 14 }}>
              or <span style={{ color: "var(--lc-cyan)" }}>browse files</span> to begin forensic analysis
            </p>
            <p className="lc-chip">Supported: MP4 · MOV · AVI · MKV · WEBM · M4V · max {MAX_MB}MB</p>
          </>
        ) : (
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 14, justifyContent: "center" }}>
              <FileVideo size={28} color="#22d3ee" />
              <div style={{ textAlign: "left" }}>
                <div style={{ color: "#fff", fontWeight: 600, wordBreak: "break-all" }} data-testid="selected-filename">
                  {file.name}
                </div>
                <div style={{ color: "var(--lc-muted)", fontSize: 12 }}>{formatBytes(file.size)}</div>
              </div>
              <button
                className="lc-btn"
                style={{ background: "transparent", border: "1px solid var(--lc-border)", borderRadius: 8, padding: 6, cursor: "pointer" }}
                onClick={(e) => { e.stopPropagation(); setFile(null); setError(""); }}
                data-testid="clear-file-btn"
                aria-label="Remove file"
              >
                <X size={16} color="#7c8aa5" />
              </button>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 14, color: "var(--lc-red)", fontSize: 13 }} data-testid="upload-error">
          <ShieldAlert size={16} /> {error}
        </div>
      )}

      <button
        className="lc-btn"
        disabled={!file || disabled}
        onClick={() => file && onAnalyze(file)}
        data-testid="analyze-btn"
        style={{
          marginTop: 22,
          width: "100%",
          padding: "16px",
          borderRadius: 12,
          border: "none",
          cursor: !file || disabled ? "not-allowed" : "pointer",
          fontFamily: "Archivo, sans-serif",
          fontWeight: 800,
          letterSpacing: "0.08em",
          fontSize: 15,
          color: !file || disabled ? "#4b5a74" : "#04121a",
          background: !file || disabled ? "#111b2d" : "linear-gradient(90deg, #22d3ee, #34d399)",
          boxShadow: !file || disabled ? "none" : "0 14px 40px -14px #22d3ee",
        }}
      >
        {disabled ? "ANALYZING…" : "RUN FORENSIC ANALYSIS"}
      </button>
    </div>
  );
};

export default UploadZone;
