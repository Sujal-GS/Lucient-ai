"use client"

import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { motion } from "framer-motion"
import { useRouter } from "next/navigation"
import { 
  Cpu, 
  Layers, 
  Activity, 
  Binary, 
  Clock, 
  Sparkles, 
  ArrowRight, 
  GitMerge, 
  Sliders, 
  AlertTriangle,
  FileCheck2
} from "lucide-react"

const ease = [0.22, 1, 0.36, 1] as const

const PIPELINE_LADDER = [
  { step: "01", label: "INPUT MEDIA", desc: "MP4 / MOV / AVI / WEBM / JPG / PNG container ingest" },
  { step: "02", label: "FRAME / FACE EXTRACTION", desc: "Haar cascade face localization, tight bounding crops & frame sampling" },
  { step: "03", label: "MULTIPLE FORENSIC SIGNALS", desc: "Concurrent multi-domain analysis across spatial, spectral & container layers" },
  { step: "04", label: "EVIDENCE EXTRACTION LAYER", desc: "Extraction of granular technical findings, peak frequencies & EXIF tokens" },
  { step: "05", label: "CALIBRATED FUSION", desc: "Empirical logistic regression fusion calibrated on held-out test benchmarks" },
  { step: "06", label: "RISK ASSESSMENT", desc: "Classification into 4 transparent tiers: Low, Medium, High, Critical" },
  { step: "07", label: "EXPLAINABLE REPORT", desc: "Cryptographic 2-page PDF audit dossier & interactive telemetry scorecard" },
]

const PRIMARY_SIGNALS = [
  {
    name: "Primary Visual Analysis",
    tech: "Xception Neural Classifier",
    role: "Primary Calibrated Classifier",
    calibration: "99.8% Calibrated Contribution",
    description:
      "Deep convolutional network trained on high-resolution FaceForensics++ benchmarks. Analyzes face crops (299x299) to identify subtle facial warping, blending boundaries, and synthesis artifacts.",
    tag: "PRIMARY / CALIBRATED",
    icon: Cpu,
  },
  {
    name: "Frequency Domain Analysis",
    tech: "2D Fast Fourier Transform (FFT)",
    role: "Spectral Periodic Artifacts",
    calibration: "0.2% Calibrated Contribution",
    description:
      "2D power spectrum transformation identifying high-frequency periodicity, checkerboard upsampling artifacts, and spectral energy anomalies typical of generative autoencoders and GAN generators.",
    tag: "PRIMARY / CALIBRATED",
    icon: Activity,
  },
  {
    name: "Provenance & Metadata Review",
    tech: "Container & EXIF Integrity Audit",
    role: "Camera / Software Fingerprints",
    calibration: "0.0% Calibrated Contribution",
    description:
      "Deterministic token inspection across EXIF tags, encoder software strings, canonical synthetic aspect ratios (1024x1024, 768x1344), and hardware optical camera verification.",
    tag: "PRIMARY / CALIBRATED",
    icon: Binary,
  },
]

const AUXILIARY_SIGNALS = [
  {
    name: "Custom Neural Forensics",
    tech: "Scratch-Trained LucentCNN",
    role: "Independent Auxiliary Signal",
    calibration: "Auxiliary / Non-Fused",
    description:
      "Custom in-house convolutional neural network trained from scratch without ImageNet transfer bias. Acts as an independent visual witness to cross-examine primary Xception detections.",
    tag: "AUXILIARY / SUPPORTING",
    icon: Layers,
  },
  {
    name: "Temporal Flow Forensics",
    tech: "Dense Optical Flow (Farneback)",
    role: "Motion Coherence",
    calibration: "Auxiliary / Non-Fused",
    description:
      "Inter-frame motion field analysis tracking temporal velocity vectors across consecutive frames to detect unnatural facial warping and eyelid frame-to-frame jitter.",
    tag: "AUXILIARY / SUPPORTING",
    icon: Clock,
  },
  {
    name: "Multimodal AI Review",
    tech: "Gemini Contextual Forensics",
    role: "Physical Plausibility Review",
    calibration: "Auxiliary / Non-Fused",
    description:
      "Independent multimodal reasoning review evaluating lighting consistency, anatomical realism, reflection plausibility, and scene-level coherence.",
    tag: "AUXILIARY / SUPPORTING",
    icon: Sparkles,
  },
]

export default function IntelligencePage() {
  const router = useRouter()

  return (
    <div className="min-h-screen dot-grid-bg flex flex-col">
      <Navbar />

      <main className="flex-1 flex flex-col items-center px-6 py-12 lg:px-12 max-w-6xl mx-auto w-full space-y-16">
        {/* Header Hero */}
        <div className="text-center space-y-4 max-w-3xl pt-6">
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, ease }}
            className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-[#ea580c]/30 bg-[#ea580c]/10 text-[#ea580c] font-mono text-xs uppercase tracking-widest"
          >
            <span className="h-1.5 w-1.5 rounded-full bg-[#ea580c] animate-pulse" />
            Architecture & Forensic Science
          </motion.div>

          <motion.h1
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1, ease }}
            className="font-pixel text-4xl sm:text-5xl lg:text-6xl text-foreground tracking-tight"
          >
            FORENSIC INTELLIGENCE
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2, ease }}
            className="text-base sm:text-lg text-muted-foreground font-mono leading-relaxed"
          >
            The scientific architecture and multi-layered methodology behind Lucent&apos;s evidence extraction and calibrated decision fusion.
          </motion.p>
        </div>

        {/* Architecture Pipeline Ladder */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, ease }}
          className="w-full p-8 rounded-2xl border border-border bg-background/80 backdrop-blur-sm space-y-6"
        >
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-2 border-b border-border pb-4">
            <div>
              <h2 className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
                DATAFLOW HIERARCHY
              </h2>
              <p className="text-xl font-semibold text-foreground mt-1">
                End-to-End Forensic Processing Chain
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground">
              7-Stage Synchronous Evaluation
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-7 gap-3 pt-2">
            {PIPELINE_LADDER.map((p, idx) => (
              <div 
                key={p.step} 
                className="relative p-4 rounded-xl border border-border/80 bg-muted/20 flex flex-col justify-start gap-3 group hover:border-[#ea580c]/50 transition-colors h-full"
              >
                <div className="flex items-center justify-between pb-2.5 border-b border-border/40">
                  <span className="font-pixel text-lg text-[#ea580c] font-bold">{p.step}</span>
                  {idx < PIPELINE_LADDER.length - 1 ? (
                    <span className="hidden md:inline text-muted-foreground/40 font-mono text-xs">→</span>
                  ) : (
                    <span className="h-1.5 w-1.5 rounded-full bg-[#ea580c]" />
                  )}
                </div>
                <div className="min-h-[38px] flex items-center">
                  <h4 className="font-mono font-bold text-xs text-foreground tracking-wider uppercase leading-snug">
                    {p.label}
                  </h4>
                </div>
                <p className="text-[11px] font-mono text-muted-foreground leading-relaxed">
                  {p.desc}
                </p>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Primary Signals Section */}
        <div className="space-y-6 w-full">
          <div className="flex items-center justify-between border-b border-border pb-4">
            <div>
              <span className="inline-block px-2.5 py-0.5 rounded bg-emerald-500/10 text-emerald-500 font-mono text-[11px] font-bold tracking-widest uppercase mb-1">
                PRIMARY TIER
              </span>
              <h3 className="text-2xl font-bold text-foreground">
                Numerically Fused Calibrated Signals
              </h3>
            </div>
            <span className="text-xs font-mono text-muted-foreground hidden sm:inline">
              Governs Primary Risk Tier
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {PRIMARY_SIGNALS.map((sig, i) => {
              const Icon = sig.icon
              return (
                <motion.div
                  key={sig.name}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: i * 0.08, duration: 0.5, ease }}
                  className="p-6 rounded-xl border border-border bg-background/60 backdrop-blur-sm flex flex-col justify-start gap-4 hover:border-emerald-500/40 transition-colors h-full"
                >
                  <div className="flex items-center justify-between pb-3 border-b border-border/40">
                    <div className="h-10 w-10 rounded-lg bg-emerald-500/10 text-emerald-500 flex items-center justify-center">
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className="text-[10px] font-mono px-2.5 py-1 rounded bg-muted text-muted-foreground border border-border/50">
                      {sig.calibration}
                    </span>
                  </div>
                  <div className="min-h-[44px] flex flex-col justify-center">
                    <h4 className="font-bold text-base text-foreground leading-snug">{sig.name}</h4>
                    <p className="text-xs font-mono text-[#ea580c] mt-0.5">{sig.tech}</p>
                  </div>
                  <p className="text-xs font-mono text-muted-foreground leading-relaxed">
                    {sig.description}
                  </p>
                </motion.div>
              )
            })}
          </div>
        </div>

        {/* Auxiliary Signals Section */}
        <div className="space-y-6 w-full">
          <div className="flex items-center justify-between border-b border-border pb-4">
            <div>
              <span className="inline-block px-2.5 py-0.5 rounded bg-sky-500/10 text-sky-500 font-mono text-[11px] font-bold tracking-widest uppercase mb-1">
                AUXILIARY TIER
              </span>
              <h3 className="text-2xl font-bold text-foreground">
                Independent Supporting Signals
              </h3>
            </div>
            <span className="text-xs font-mono text-muted-foreground hidden sm:inline">
              Surfaces Disagreements
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {AUXILIARY_SIGNALS.map((sig, i) => {
              const Icon = sig.icon
              return (
                <motion.div
                  key={sig.name}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: i * 0.08, duration: 0.5, ease }}
                  className="p-6 rounded-xl border border-border bg-background/60 backdrop-blur-sm flex flex-col justify-start gap-4 hover:border-sky-500/40 transition-colors h-full"
                >
                  <div className="flex items-center justify-between pb-3 border-b border-border/40">
                    <div className="h-10 w-10 rounded-lg bg-sky-500/10 text-sky-500 flex items-center justify-center">
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className="text-[10px] font-mono px-2.5 py-1 rounded bg-muted text-muted-foreground border border-border/50">
                      {sig.calibration}
                    </span>
                  </div>
                  <div className="min-h-[44px] flex flex-col justify-center">
                    <h4 className="font-bold text-base text-foreground leading-snug">{sig.name}</h4>
                    <p className="text-xs font-mono text-[#ea580c] mt-0.5">{sig.tech}</p>
                  </div>
                  <p className="text-xs font-mono text-muted-foreground leading-relaxed">
                    {sig.description}
                  </p>
                </motion.div>
              )
            })}
          </div>
        </div>

        {/* Why Multiple Signals Section */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, ease }}
          className="w-full p-8 rounded-2xl border border-[#ea580c]/30 bg-background/80 backdrop-blur-sm space-y-6"
        >
          <div className="space-y-2">
            <h2 className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
              THE MULTI-SIGNAL PHILOSOPHY
            </h2>
            <h3 className="text-2xl font-bold text-foreground">
              Why Multiple Signals?
            </h3>
          </div>

          <blockquote className="p-4 rounded-xl border-l-4 border-[#ea580c] bg-muted/20 font-mono text-sm sm:text-base text-foreground italic leading-relaxed">
            &ldquo;No single detector is treated as an unquestionable authority. Lucent combines different forms of forensic evidence and surfaces disagreement when signals conflict.&rdquo;
          </blockquote>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-2">
            <div className="p-5 rounded-xl border border-border/60 bg-muted/20 space-y-2 flex flex-col justify-start h-full">
              <h4 className="font-mono text-xs uppercase font-bold text-foreground flex items-center gap-2">
                <Sliders className="h-4 w-4 text-[#ea580c]" /> Bias Mitigation
              </h4>
              <p className="text-xs font-mono text-muted-foreground leading-relaxed">
                Pretrained models frequently inherit blind spots from training distributions. Combining spatial, frequency, and metadata domains ensures resilient coverage.
              </p>
            </div>
            <div className="p-5 rounded-xl border border-border/60 bg-muted/20 space-y-2 flex flex-col justify-start h-full">
              <h4 className="font-mono text-xs uppercase font-bold text-foreground flex items-center gap-2">
                <GitMerge className="h-4 w-4 text-[#ea580c]" /> Domain Complementarity
              </h4>
              <p className="text-xs font-mono text-muted-foreground leading-relaxed">
                While neural visual models inspect facial pixels, 2D FFT spectral transforms expose high-frequency lattice artefacts imperceptible in RGB space.
              </p>
            </div>
            <div className="p-5 rounded-xl border border-border/60 bg-muted/20 space-y-2 flex flex-col justify-start h-full">
              <h4 className="font-mono text-xs uppercase font-bold text-foreground flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-[#ea580c]" /> Transparent Conflict
              </h4>
              <p className="text-xs font-mono text-muted-foreground leading-relaxed">
                When signals diverge (e.g. primary Xception vs auxiliary LucentCNN or Gemini), Lucent explicitly flags the disagreement rather than averaging them into false certainty.
              </p>
            </div>
          </div>
        </motion.div>

        {/* CTA Card */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, ease }}
          className="w-full p-8 sm:p-12 rounded-2xl border border-[#ea580c]/30 bg-gradient-to-b from-background/90 to-[#ea580c]/5 text-center space-y-6"
        >
          <div className="space-y-2 max-w-xl mx-auto">
            <h3 className="font-pixel text-2xl sm:text-3xl text-foreground">
              TEST THE FORENSIC ENGINE
            </h3>
            <p className="text-xs sm:text-sm font-mono text-muted-foreground">
              Experience the multi-signal cross-examination pipeline on your digital media files.
            </p>
          </div>

          <button
            onClick={() => router.push('/analyze')}
            className="inline-flex items-center gap-3 bg-[#ea580c] hover:bg-[#ea580c]/90 text-white font-mono text-xs uppercase tracking-widest font-bold px-8 py-3.5 rounded-lg transition-all shadow-lg hover:shadow-[#ea580c]/20"
          >
            <span>Analyze Media</span>
            <ArrowRight size={16} />
          </button>
        </motion.div>
      </main>

      <Footer />
    </div>
  )
}
