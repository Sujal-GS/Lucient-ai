// Shapes match the ACTUAL backend response (Lucent-main/backend/lucent/pipeline.py
// `_assemble()` and server.py's /api/analyze, /api/analysis/{case_id}). The
// frontend never computes or infers any of these values -- it only renders
// what the backend returns.

export type RiskTier = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL" | "INCONCLUSIVE"

export interface SignalDetail {
  score: number
  finding: string
  available: boolean
  low_confidence?: boolean
  frames_analyzed?: number
  faces_found?: number
  method?: string
  model_id?: string
  indicators?: string[]
  metadata?: Record<string, unknown>
}

export interface EvidenceItem {
  signal: string
  score: number | null
  finding: string
  available: boolean
  low_confidence: boolean
}

export type GeminiAssessment = "consistent" | "minor_anomalies" | "suspicious" | "highly_suspicious"

export interface GeminiFinding {
  category: string
  severity: "none" | "low" | "moderate" | "high"
  confidence: number
  finding: string
}

export interface MultimodalDetail {
  available: boolean
  error: string | null
  overall_assessment: GeminiAssessment | null
  confidence: number | null
  findings: GeminiFinding[]
  limitations: string[]
  model?: string
  analysis_mode?: "native_video" | "sampled_frames"
}

// Temporal Analysis is a NEW, exploratory, uncalibrated heuristic signal
// (optical-flow-based) -- not a trained classifier, and not yet validated to
// add predictive value. See backend/lucent/temporal_forensics.py.
export type TemporalLevel = "LOW ANOMALY" | "MODERATE ANOMALY" | "HIGH ANOMALY"

export interface TemporalDetail {
  score: number
  level: TemporalLevel
  finding: string
  pairs_analyzed: number
  mean_face_background_coherence: number | null
  mean_face_flow_magnitude: number
  jitter_ratio: number
  available: boolean
  low_confidence: boolean
}

// Real ExifTool (https://exiftool.org) output on the original uploaded file.
// Purely informational technical metadata -- never a forensic risk signal.
export interface ExifData {
  available: boolean
  error: string | null
  exiftool_version?: number | string
  key_info: Record<string, unknown>
  field_count: number
  groups: Record<string, Record<string, unknown>>
}

export interface AnalysisResult {
  case_id: string
  status: "completed" | "failed" | "processing"
  mock: boolean
  file: {
    filename: string
    size: number
    sha256: string
    mime_type: string
  }
  scores: {
    visual: number | null
    fft: number | null
    provenance: number | null
    final: number
  }
  risk: {
    tier: RiskTier
    label: string
    inconclusive_reason: string | null
  }
  fusion: {
    relative_contribution: Record<string, number>
    final_score: number
    risk_tier: RiskTier
    risk_label: string
    signals_used: string[]
    calibrated: boolean
  }
  evidence: EvidenceItem[]
  evidence_disagreement: string | null
  signal_details: {
    visual?: SignalDetail
    scratch_cnn?: SignalDetail
    fft?: SignalDetail
    provenance?: SignalDetail
    temporal?: TemporalDetail
    multimodal?: MultimodalDetail
  }
  analysis: {
    frames_analyzed: number
    signals_used: number
    signals: string[]
  }
  exif: ExifData
  created_at: string
}

export interface ApiError {
  detail: string
}
