"use client"

import { useState } from "react"
import { motion, AnimatePresence } from "framer-motion"
import {
  Binary,
  ScanFace,
  Cpu,
  FileCheck,
  ArrowRight,
  ShieldCheck,
  CheckCircle2,
  Terminal,
  FileSpreadsheet,
  Download,
  Copy,
  Hash,
  Activity,
  Layers,
  Sparkles,
} from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent } from "@/components/ui/card"

const ease = [0.22, 1, 0.36, 1] as const

interface PipelineStage {
  step: string
  title: string
  shortTitle: string
  subtitle: string
  icon: typeof Binary
  tag: string
  inputs: string[]
  algorithms: string[]
  outputs: string[]
  auditTelemetry: string
}

const STAGES: PipelineStage[] = [
  {
    step: "01",
    title: "Container Ingest & Cryptographic Integrity",
    shortTitle: "Ingest & Hashing",
    subtitle: "Bitstream validation and immutable SHA-256 fingerprinting",
    icon: Binary,
    tag: "CHAIN OF CUSTODY",
    inputs: [
      "Raw video / image stream (MP4, MOV, MKV, WebM, PNG, JPG)",
      "Multi-part chunked payload with size and MIME enforcement",
    ],
    algorithms: [
      "Streaming SHA-256 cryptographic digest computation",
      "ExifTool bitstream inspection & metadata group parsing",
      "Codec header & framerate consistency verification",
    ],
    outputs: [
      "Unique Case ID: LUC-2026-XXXXXX",
      "Cryptographic SHA-256 verification string",
      "Normalized container metadata registry",
    ],
    auditTelemetry: "SHA-256 Checksum Computed | ExifTool Engine v12.70 Verified",
  },
  {
    step: "02",
    title: "Facial Tracking & Dual-Resolution Normalization",
    shortTitle: "Spatial Preprocessing",
    subtitle: "Temporal keyframe sampling and aspect-locked facial crops",
    icon: ScanFace,
    tag: "SPATIAL NORMALIZATION",
    inputs: [
      "Decoded video frame stream or static high-res image",
      "Configurable temporal sampling stride (8-16 frames)",
    ],
    algorithms: [
      "Haar-Cascade primary face localization & bounding box tracking",
      "Square 1.25× aspect-locked facial crop extraction",
      "Dual normalization: 299×299 (Xception) & 224×224 (LucentCNN)",
      "Minimum face coverage validation (Threshold: 50%)",
    ],
    outputs: [
      "Standardized RGB face tensors",
      "Temporal keyframe sequence buffer",
      "Face coverage & tracking confidence score",
    ],
    auditTelemetry: "299x299 & 224x224 Facial Tensors Extracted | Coverage: 100%",
  },
  {
    step: "03",
    title: "Calibrated Multi-Signal Forensic Fusion",
    shortTitle: "Multi-Model Fusion",
    subtitle: "Parallel model inference with frozen logistic regression calibration",
    icon: Cpu,
    tag: "FROZEN CALIBRATION",
    inputs: [
      "Normalized spatial crops",
      "Decoded frame pairs for optical flow",
      "Container technical metadata dictionary",
    ],
    algorithms: [
      "Fine-Tuned Xception Deepfake Core (99.8% Calibrated Weight)",
      "Auxiliary Scratch LucentCNN 5-Block Residual Check (4.89M params)",
      "2D-FFT Radial Power Spectrum anomaly scoring",
      "Frozen logistic regression fusion: P(fake) = σ(β₀ + ∑ βᵢ·xᵢ)",
    ],
    outputs: [
      "Quantitative Risk Score (0 - 100)",
      "Calibrated Risk Tier: LOW / MEDIUM / HIGH / CRITICAL",
      "Signal Disagreement diagnostic alerts",
    ],
    auditTelemetry: "Fusion Invariants Verified | Logistic Calibrated Output: 98.3%",
  },
  {
    step: "04",
    title: "Auditable Reporting & Cryptographic Export",
    shortTitle: "Report & Export",
    subtitle: "One-click structured clipboard audit and cyber-styled PDF generation",
    icon: FileCheck,
    tag: "EVIDENTIARY AUDIT",
    inputs: [
      "Fused multi-signal forensic results",
      "ExifTool container breakdown",
      "Chain-of-custody timestamp & SHA-256 hash",
    ],
    algorithms: [
      "ReportLab vector rendering matching Lucent.AI theme",
      "Automated alternating-row metadata pagination",
      "Structured forensic text clipboard serialization",
    ],
    outputs: [
      "Downloadable Case PDF Report ({case_id}_lucent_report.pdf)",
      "Downloadable Technical EXIF PDF ({case_id}_exif_report.pdf)",
      "Instant structured clipboard audit snippet",
    ],
    auditTelemetry: "Audit-Ready PDF Generated | Tamper-Evident Report Signoff",
  },
]

export function PipelineFlow() {
  const [activeStep, setActiveStep] = useState<number>(0)
  const current = STAGES[activeStep]

  return (
    <section id="pipeline-flow" className="relative w-full px-6 py-20 lg:px-12 bg-gradient-to-b from-transparent via-muted/15 to-muted/20">
      {/* Top glowing ambient gradient bridge instead of a hard line */}
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-3/4 max-w-4xl h-px bg-gradient-to-r from-transparent via-[#ea580c]/50 to-transparent" />
      <div className="absolute -top-16 left-1/2 -translate-x-1/2 w-96 h-32 bg-[#ea580c]/5 blur-3xl pointer-events-none rounded-full" />

      <div className="max-w-6xl mx-auto flex flex-col gap-12">
        {/* Section Header */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-6 border-b border-border">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <span className="text-[11px] font-mono tracking-widest text-[#ea580c] uppercase font-bold">
                {"// FORENSIC PIPELINE ARCHITECTURE"}
              </span>
              <Badge variant="outline" className="text-[10px] font-mono px-2 py-0.5 border-[#ea580c]/40 text-[#ea580c]">
                4-STAGE AUDIT FLOW
              </Badge>
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold font-mono tracking-tight text-foreground uppercase">
              How Lucent.AI Evaluates Media
            </h2>
            <p className="text-sm text-muted-foreground font-mono max-w-2xl">
              From raw byte stream ingestion to calibrated probabilistic fusion and tamper-evident PDF export.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs font-mono text-muted-foreground shrink-0">
            <ShieldCheck className="h-4 w-4 text-emerald-500" />
            <span>DETERMINISTIC & REPRODUCIBLE</span>
          </div>
        </div>

        {/* 4 Interactive Step Buttons */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {STAGES.map((stage, idx) => {
            const Icon = stage.icon
            const isSelected = activeStep === idx

            return (
              <button
                key={stage.step}
                onClick={() => setActiveStep(idx)}
                className={`relative flex flex-col text-left p-5 rounded-lg border transition-all duration-200 font-mono ${
                  isSelected
                    ? "border-[#ea580c] bg-card shadow-md shadow-[#ea580c]/5 ring-1 ring-[#ea580c]/30"
                    : "border-border/70 bg-card/40 hover:bg-card hover:border-border"
                }`}
              >
                <div className="flex items-center justify-between w-full mb-3">
                  <span className={`text-xs font-bold ${isSelected ? "text-[#ea580c]" : "text-muted-foreground"}`}>
                    STAGE {stage.step}
                  </span>
                  <div className={`p-1.5 rounded ${isSelected ? "bg-[#ea580c] text-white" : "bg-muted text-muted-foreground"}`}>
                    <Icon className="h-4 w-4" />
                  </div>
                </div>

                <div className="text-sm font-semibold text-foreground tracking-tight mb-1">
                  {stage.shortTitle}
                </div>
                <div className="text-[11px] text-muted-foreground line-clamp-2 leading-relaxed">
                  {stage.subtitle}
                </div>

                {isSelected && (
                  <motion.div
                    layoutId="pipeline-active-indicator"
                    className="absolute -bottom-px left-4 right-4 h-0.5 bg-[#ea580c]"
                  />
                )}
              </button>
            )
          })}
        </div>

        {/* Detailed Stage Deep-Dive Card */}
        <AnimatePresence mode="wait">
          <motion.div
            key={current.step}
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -15 }}
            transition={{ duration: 0.35, ease }}
            className="p-6 sm:p-8 rounded-lg border border-border bg-card/70 backdrop-blur-sm space-y-6 font-mono"
          >
            {/* Stage Title Bar */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-border">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-md bg-[#ea580c]/10 border border-[#ea580c]/30 flex items-center justify-center text-[#ea580c] shrink-0">
                  <current.icon className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-xs text-[#ea580c] font-bold uppercase">
                    STAGE {current.step} OF 04 &bull; {current.tag}
                  </div>
                  <h3 className="text-lg font-bold text-foreground">
                    {current.title}
                  </h3>
                </div>
              </div>
              <Badge variant="outline" className="text-xs font-mono border-border/70 text-muted-foreground shrink-0 self-start sm:self-auto">
                {current.auditTelemetry}
              </Badge>
            </div>

            {/* 3-Column Breakdown: Inputs -> Processing -> Outputs */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {/* Inputs */}
              <div className="p-4 rounded-md bg-muted/40 border border-border/40 space-y-3">
                <div className="text-xs font-bold text-foreground uppercase flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-blue-500" />
                  Stage Inputs
                </div>
                <ul className="space-y-2 text-xs text-muted-foreground">
                  {current.inputs.map((item, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-foreground font-bold">&bull;</span>
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Core Processing Algorithms */}
              <div className="p-4 rounded-md bg-muted/40 border border-border/40 space-y-3">
                <div className="text-xs font-bold text-foreground uppercase flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-[#ea580c]" />
                  Core Processing & Logic
                </div>
                <ul className="space-y-2 text-xs text-muted-foreground">
                  {current.algorithms.map((item, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-[#ea580c] font-bold">&bull;</span>
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Verified Outputs */}
              <div className="p-4 rounded-md bg-muted/40 border border-border/40 space-y-3">
                <div className="text-xs font-bold text-foreground uppercase flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-emerald-500" />
                  Verified Outputs
                </div>
                <ul className="space-y-2 text-xs text-muted-foreground">
                  {current.outputs.map((item, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 shrink-0 mt-0.5" />
                      <span className="text-foreground/90">{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            {/* Bottom Step Navigation Action */}
            <div className="flex items-center justify-between pt-4 border-t border-border/60 text-xs">
              <span className="text-muted-foreground">
                Next: {STAGES[(activeStep + 1) % STAGES.length].shortTitle}
              </span>
              <button
                onClick={() => setActiveStep((activeStep + 1) % STAGES.length)}
                className="text-[#ea580c] font-bold hover:underline flex items-center gap-1.5"
              >
                <span>Proceed to Stage {STAGES[(activeStep + 1) % STAGES.length].step}</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </motion.div>
        </AnimatePresence>
      </div>
    </section>
  )
}

