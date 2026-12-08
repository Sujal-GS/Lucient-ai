"use client"

import { useState } from "react"
import { motion } from "framer-motion"
import {
  Activity,
  Cpu,
  Radio,
  FileCheck2,
  Waves,
  Sparkles,
  ShieldCheck,
  CheckCircle2,
  AlertCircle,
  Eye,
  Layers,
  Fingerprint,
  ChevronDown,
} from "lucide-react"
import { Badge } from "@/components/ui/badge"

const ease = [0.22, 1, 0.36, 1] as const

const SIGNALS = [
  {
    id: "visual",
    title: "Primary Visual AI (Xception)",
    tag: "99.8% FUSION WEIGHT",
    badgeVariant: "default" as const,
    icon: Cpu,
    stat: "96.31%",
    statLabel: "Video Benchmark Accuracy",
    description:
      "Deep convolutional network fine-tuned on high-resolution FaceForensics++ datasets. Analyzes 299×299 facial crops with calibrated probability output.",
    features: [
      "96.31% Video Accuracy (809/840 Held-Out)",
      "0.9946 ROC-AUC | 0.9989 PR-AUC",
      "Frozen Calibration Logistic Core",
    ],
    accent: "text-blue-500 border-blue-500/30 bg-blue-500/5",
  },
  {
    id: "cnn",
    title: "Auxiliary Neural Core (LucentCNN)",
    tag: "SCRATCH-TRAINED",
    badgeVariant: "secondary" as const,
    icon: Fingerprint,
    stat: "4.89M",
    statLabel: "Parameters (Epoch 11)",
    description:
      "Custom 5-block residual architecture (32 → 64 → 128 → 256 → 512) trained from scratch without pretrained weights as an independent diagnostic check.",
    features: [
      "224×224 Facial Region Normalization",
      "Zero Pretrained Backbone Dependency",
      "Independent Disagreement Surfacing",
    ],
    accent: "text-purple-500 border-purple-500/30 bg-purple-500/5 group-hover:border-purple-500/60 group-hover:shadow-purple-500/20",
  },
  {
    id: "fft",
    title: "Spectral 2D Frequency Forensics",
    tag: "SPECTRAL DOMAIN",
    badgeVariant: "secondary" as const,
    icon: Radio,
    stat: "2D-FFT",
    statLabel: "Log Power Spectrum",
    description:
      "Fast Fourier Transform frequency analysis exposing synthetic high-frequency grid artifacts, GAN checkerboard patterns, and upsampling anomalies.",
    features: [
      "Azimuthal Radial Profile Integration",
      "Checkerboard Artifact Localization",
      "Spectral Decay Gradient Inspection",
    ],
    accent: "text-emerald-500 border-emerald-500/30 bg-emerald-500/5 group-hover:border-emerald-500/60 group-hover:shadow-emerald-500/20",
  },
  {
    id: "provenance",
    title: "Container & Sensor Provenance",
    tag: "EXIFTOOL INTEGRATED",
    badgeVariant: "secondary" as const,
    icon: FileCheck2,
    stat: "100%",
    statLabel: "Bitstream Container Audit",
    description:
      "In-depth inspection of container bitstream tags, codec headers, video frame-rates, resolution profiles, and camera EXIF sensor markers.",
    features: [
      "Real-time ExifTool Technical Parsing",
      "Cryptographic SHA-256 Hash Generation",
      "One-Click PDF & Clipboard Export",
    ],
    accent: "text-amber-500 border-amber-500/30 bg-amber-500/5 group-hover:border-amber-500/60 group-hover:shadow-amber-500/20",
  },
  {
    id: "temporal",
    title: "Optical Flow & Temporal Jitter",
    tag: "MOTION DYNAMICS",
    badgeVariant: "secondary" as const,
    icon: Waves,
    stat: "Farneback",
    statLabel: "Dense Motion Fields",
    description:
      "Evaluates frame-to-frame motion coherence, boundary phase shifts, and facial jitter ratios to catch synthetic temporal flickering.",
    features: [
      "Face-to-Background Coherence Ratio",
      "Boundary Phase Distortion Tracking",
      "Dense Optical Flow Vector Field",
    ],
    accent: "text-cyan-500 border-cyan-500/30 bg-cyan-500/5 group-hover:border-cyan-500/60 group-hover:shadow-cyan-500/20",
  },
  {
    id: "multimodal",
    title: "Multimodal AI Reasoning",
    tag: "EXPLAINABLE AI",
    badgeVariant: "secondary" as const,
    icon: Sparkles,
    stat: "Semantic",
    statLabel: "Forensic Explainability",
    description:
      "Contextual reasoning across scene lighting, reflections, physical shadow geometry, and semantic manipulation artifacts with human-readable audit notes.",
    features: [
      "Physical Lighting & Shadow Consistency",
      "Corneal Reflection Anomaly Scoring",
      "Non-Linear Morphing Boundary Notes",
    ],
    accent: "text-rose-500 border-rose-500/30 bg-rose-500/5 group-hover:border-rose-500/60 group-hover:shadow-rose-500/20",
  },
]

export function ForensicsBento() {
  const [hoveredSignal, setHoveredSignal] = useState<string | null>(null)

  return (
    <section id="forensics-matrix" className="relative w-full px-6 py-20 lg:px-12 bg-gradient-to-b from-transparent via-muted/15 to-muted/20">
      {/* Top ambient gradient beam transition instead of a hard line */}
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-3/4 max-w-4xl h-px bg-gradient-to-r from-transparent via-[#ea580c]/50 to-transparent" />
      <div className="absolute -top-16 left-1/2 -translate-x-1/2 w-96 h-32 bg-[#ea580c]/5 blur-3xl pointer-events-none rounded-full" />

      <div className="max-w-6xl mx-auto flex flex-col gap-12">
        {/* Section Header */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-6 border-b border-border">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <span className="text-[11px] font-mono tracking-widest text-[#ea580c] uppercase font-bold">
                {"// FORENSIC SIGNAL MATRIX"}
              </span>
              <Badge variant="outline" className="text-[10px] font-mono px-2 py-0.5 border-[#ea580c]/40 text-[#ea580c]">
                6-LAYER ENGINE
              </Badge>
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold font-mono tracking-tight text-foreground uppercase">
              Multi-Signal Detection Architecture
            </h2>
            <p className="text-sm text-muted-foreground font-mono max-w-2xl">
              Lucent.AI never relies on a single opaque model. Every asset is evaluated across spatial, spectral, temporal, neural, and container bitstream domains.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs font-mono text-muted-foreground shrink-0">
            <Activity className="h-4 w-4 text-[#ea580c] animate-pulse" />
            <span>FROZEN CALIBRATION: ACTIVE</span>
          </div>
        </div>

        {/* 6-Card Bento Grid with Dynamic Hover */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {SIGNALS.map((signal, i) => {
            const Icon = signal.icon
            const isHovered = hoveredSignal === signal.id

            return (
              <motion.div
                key={signal.id}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, margin: "-40px" }}
                whileHover={{ y: -6, transition: { duration: 0.2, ease: "easeOut" } }}
                transition={{ duration: 0.5, delay: i * 0.08, ease }}
                onMouseEnter={() => setHoveredSignal(signal.id)}
                onMouseLeave={() => setHoveredSignal(null)}
                className="group relative flex flex-col justify-between p-6 rounded-lg border border-border/70 bg-card/60 backdrop-blur-sm transition-all duration-300 cursor-pointer hover:border-[#ea580c] hover:shadow-xl hover:shadow-[#ea580c]/10 hover:bg-card"
              >
                {/* Subtle Hover Gradient Glow */}
                <div className="absolute inset-0 rounded-lg bg-gradient-to-br from-[#ea580c]/8 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-300 pointer-events-none" />

                {/* Top Row: Icon & Badge */}
                <div className="relative z-10 flex items-start justify-between gap-4">
                  <div className={`p-2.5 rounded-md border ${signal.accent} transition-all duration-300 group-hover:scale-110 shadow-sm`}>
                    <Icon className="h-5 w-5" />
                  </div>
                  <Badge
                    variant="outline"
                    className="text-[10px] font-mono tracking-wider border-border/60 uppercase transition-colors duration-200 group-hover:border-[#ea580c]/40 group-hover:text-[#ea580c]"
                  >
                    {signal.tag}
                  </Badge>
                </div>

                {/* Middle: Title & Stat */}
                <div className="relative z-10 my-5 space-y-2">
                  <h3 className="text-base font-semibold font-mono text-foreground tracking-tight transition-colors duration-200 group-hover:text-[#ea580c]">
                    {signal.title}
                  </h3>
                  <div className="flex items-baseline gap-2">
                    <span className="text-2xl font-bold font-mono tracking-tight text-foreground transition-transform duration-200 group-hover:scale-[1.02]">
                      {signal.stat}
                    </span>
                    <span className="text-[11px] font-mono text-muted-foreground">
                      {signal.statLabel}
                    </span>
                  </div>
                  <p className="text-xs text-muted-foreground font-mono leading-relaxed pt-1">
                    {signal.description}
                  </p>
                </div>

                {/* Bottom: Feature Checklist */}
                <div className="relative z-10 pt-4 border-t border-border/50 space-y-1.5">
                  {signal.features.map((feat, idx) => (
                    <div key={idx} className="flex items-center gap-2 text-[11px] font-mono text-muted-foreground/90 transition-colors duration-200 group-hover:text-foreground">
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 shrink-0 group-hover:text-[#ea580c] transition-colors duration-200" />
                      <span className="truncate">{feat}</span>
                    </div>
                  ))}
                </div>

                {/* Active bottom orange accent bar on hover */}
                <div className="absolute -bottom-px left-6 right-6 h-0.5 bg-[#ea580c] opacity-0 group-hover:opacity-100 scale-x-50 group-hover:scale-x-100 transition-all duration-300 origin-center" />
              </motion.div>
            )
          })}
        </div>

        {/* Live Calibration Banner */}
        <div className="p-4 rounded-lg border border-border/70 bg-card/40 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs font-mono">
          <div className="flex items-center gap-3">
            <ShieldCheck className="h-5 w-5 text-emerald-500 shrink-0" />
            <div>
              <span className="font-semibold text-foreground">Calibrated Multi-Model Logistic Regression</span>
              <p className="text-[11px] text-muted-foreground">
                Primary Fusion: Visual (99.8%) + FFT (0.2%) + Provenance (0.0%). LucentCNN runs as an independent diagnostic check.
              </p>
            </div>
          </div>
          <a
            href="/analyze"
            className="text-[11px] font-semibold text-[#ea580c] hover:underline shrink-0 flex items-center gap-1"
          >
            Launch Forensic Analysis &rarr;
          </a>
        </div>

        {/* Dynamic Scroll Transition to Comparison Slider */}
        <div className="flex flex-col items-center pt-2">
          <div
            onClick={() => {
              const el = document.getElementById("comparison-slider")
              if (el) el.scrollIntoView({ behavior: "smooth" })
            }}
            className="flex items-center gap-2 px-3.5 py-1.5 rounded-full border border-border/70 bg-card/60 backdrop-blur-md text-[11px] font-mono text-muted-foreground hover:text-foreground hover:border-[#ea580c]/60 hover:bg-card transition-all duration-300 cursor-pointer select-none group shadow-sm"
          >
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#ea580c] opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-[#ea580c]" />
            </span>
            <span className="tracking-widest uppercase text-[10px]">EXPLORE INTERACTIVE SPLIT-VIEW</span>
            <ChevronDown className="w-3.5 h-3.5 text-[#ea580c] group-hover:translate-y-0.5 transition-transform duration-200" />
          </div>
        </div>
      </div>
    </section>
  )
}

