import type { RiskTier } from "./types"

export const TIER_META: Record<RiskTier, { color: string; label: string }> = {
  LOW: { color: "#34d399", label: "LOW RISK" },
  MEDIUM: { color: "#f59e0b", label: "MEDIUM RISK" },
  HIGH: { color: "#fb923c", label: "HIGH RISK" },
  CRITICAL: { color: "#f43f5e", label: "CRITICAL RISK" },
  // Deliberately neutral gray, not red or green -- this is not "probably
  // safe," it's "the system could not gather enough facial evidence to make
  // a confident call." Never rendered as a confident risk level.
  INCONCLUSIVE: { color: "#94a3b8", label: "INCONCLUSIVE" },
}

export function tierMeta(tier: RiskTier) {
  return TIER_META[tier] ?? TIER_META.LOW
}

export function tierBadgeVariant(tier: RiskTier): "default" | "destructive" | "secondary" | "outline" {
  if (tier === "CRITICAL" || tier === "HIGH") return "destructive"
  if (tier === "MEDIUM") return "default"
  if (tier === "INCONCLUSIVE") return "outline"
  return "secondary"
}

export function scoreStatusLabel(score: number): string {
  if (score >= 75) return "Strong indicator"
  if (score >= 50) return "Moderate indicator"
  if (score >= 25) return "Minor indicator"
  return "No significant indicator"
}

// Graduated severity coloring so "Moderate" doesn't read as alarming as
// "Strong" -- only the top tier uses the destructive/red treatment.
export function evidenceBadgeVariant(status: string): "default" | "destructive" | "secondary" | "outline" {
  if (status === "Inconclusive" || status === "Unavailable") return "outline"
  if (status === "Strong indicator") return "destructive"
  if (status === "Moderate indicator") return "default"
  return "secondary"
}

// Backend signal names -> non-technical, user-facing labels (never mention
// the underlying model/library by name in the product UI).
export const SIGNAL_DISPLAY_NAME: Record<string, string> = {
  visual: "Visual Analysis",
  "Visual AI": "Visual Analysis",
  scratch_cnn: "Custom Neural Forensics",
  "Lucent CNN": "Custom Neural Forensics",
  fft: "Frequency Analysis",
  FFT: "Frequency Analysis",
  provenance: "Provenance",
  Provenance: "Provenance",
  multimodal: "Multimodal Analysis",
  "Multimodal Analysis": "Multimodal Analysis",
  temporal: "Temporal Analysis",
  "Temporal Analysis": "Temporal Analysis",
}

export const SIGNAL_DESCRIPTION: Record<string, string> = {
  "Visual Analysis": "Facial-region analysis for blending, sharpness and edge artefacts consistent with synthetic media.",
  "Custom Neural Forensics": "Scratch-trained auxiliary CNN examining 224x224 facial regions independently as a supporting forensic signal.",
  "Frequency Analysis": "Frequency-domain analysis for spectral irregularities associated with generative upsampling.",
  Provenance: "File-level and container metadata review of the original uploaded media.",
  "Temporal Analysis": "Motion-consistency review across sampled frames (face motion vs. background, frame-to-frame stability). Exploratory and not yet validated as an independent detector.",
  "Multimodal Analysis": "Independent AI review of facial, temporal, lighting and motion consistency -- a secondary perspective, not a verdict.",
}

// Gemini's evidence has no numeric score (by design -- see gemini_forensics.py),
// so it needs its own status mapping distinct from the score-threshold-based
// signals. "Unavailable" (no key / API error) is kept distinct from
// "Inconclusive" (ran, but insufficient evidence) since they mean different
// things to a reviewer.
export function multimodalStatusLabel(available: boolean, assessment: string | null): string {
  if (!available) return "Unavailable"
  switch (assessment) {
    case "highly_suspicious":
      return "Strong indicator"
    case "suspicious":
      return "Moderate indicator"
    case "minor_anomalies":
      return "Minor indicator"
    case "consistent":
      return "No significant indicator"
    default:
      return "Unavailable"
  }
}

export function formatBytes(bytes: number): string {
  if (bytes === 0) return "0 B"
  const units = ["B", "KB", "MB", "GB"]
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${(bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`
}

// Provenance is treated as supporting evidence, never as proof by itself --
// a mid-range score means "some anomalies noted", not "fake", and a signal
// that couldn't run (or ran on too little reliable input, e.g. a face
// detected in only a minority of sampled video frames) is INCONCLUSIVE
// rather than displayed as a confident Strong/Moderate indicator.
export function evidenceStatus(available: boolean, lowConfidence: boolean, score: number | null): string {
  if (!available || lowConfidence || score === null) return "Inconclusive"
  return scoreStatusLabel(score)
}
