"use client"

import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { motion } from "framer-motion"
import { useRouter } from "next/navigation"
import { 
  Eye, 
  ShieldAlert, 
  Layers, 
  FileSearch, 
  Scale, 
  ArrowRight,
  Fingerprint,
  CheckCircle2,
  AlertTriangle
} from "lucide-react"

const ease = [0.22, 1, 0.36, 1] as const

const PILLARS = [
  {
    icon: Layers,
    title: "Multi-Signal Cross-Examination",
    desc: "Single-detector architectures are prone to catastrophic blind spots. Lucent combines spatial neural vision, scratch CNNs, 2D FFT spectral transforms, and EXIF container verification.",
  },
  {
    icon: FileSearch,
    title: "Explainable Findings",
    desc: "Black-box probability numbers provide little forensic value. Lucent outputs structured findings, frequency power spectrum analysis, and verifiable metadata tokens for every case.",
  },
  {
    icon: Scale,
    title: "Calibrated Decision Fusion",
    desc: "Raw neural logits are uncalibrated. Lucent applies statistical logistic regression calibrated against held-out validation benchmarks to produce reliable, well-calibrated confidence estimates.",
  },
  {
    icon: Eye,
    title: "Human-in-the-Loop Standard",
    desc: "AI forensic tools should empower expert human judgment, not supplant it. Lucent provides technical indicators designed for analysts, researchers, and verification teams.",
  },
]

const LIMITATIONS = [
  "Heavy multi-generation recompression (e.g. repeated messaging app forwarding) can degrade high-frequency spectral markers.",
  "Low face coverage or off-angle occlusions can trigger Inconclusive status to prevent false confidence.",
  "Forensic outputs provide technical probability indicators, not automated legal rulings or absolute guarantees.",
]

export default function AboutPage() {
  const router = useRouter()

  return (
    <div className="min-h-screen dot-grid-bg flex flex-col">
      <Navbar />

      <main className="flex-1 flex flex-col items-center px-6 py-12 lg:px-12 max-w-6xl mx-auto w-full space-y-16">
        {/* Header Hero */}
        <div className="text-center space-y-6 max-w-4xl pt-8">
          <motion.h1
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease }}
            className="font-pixel text-5xl sm:text-7xl lg:text-8xl text-foreground tracking-tight select-none"
          >
            ABOUT LUCENT.AI
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2, ease }}
            className="text-base sm:text-lg text-foreground font-mono leading-relaxed"
          >
            Lucent.AI is a media-forensics platform designed to help users investigate whether digital media contains indicators of synthetic generation or manipulation.
          </motion.p>
        </div>

        {/* Core Philosophy Banner */}
        <motion.div
          initial={{ opacity: 0, scale: 0.98 }}
          whileInView={{ opacity: 1, scale: 1 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, ease }}
          className="w-full p-8 rounded-2xl border border-[#ea580c]/40 bg-gradient-to-r from-background/90 via-[#ea580c]/5 to-background/90 backdrop-blur-sm text-center space-y-3"
        >
          <span className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
            CORE PHILOSOPHY
          </span>
          <h2 className="font-pixel text-2xl sm:text-4xl text-foreground">
            &ldquo;Built around evidence, not blind trust.&rdquo;
          </h2>
          <p className="text-xs sm:text-sm font-mono text-muted-foreground max-w-2xl mx-auto leading-relaxed">
            In an era where synthetic media models generate photorealistic visual output, authentic verification requires cross-domain mathematical, spatial, spectral, and container evidence.
          </p>
        </motion.div>

        {/* The Problem We Address */}
        <div className="space-y-6 w-full">
          <div className="border-b border-border pb-4">
            <h2 className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
              THE SYNTHESIS CHALLENGE
            </h2>
            <p className="text-xl font-semibold text-foreground mt-1">
              Why Synthetic Media Requires Forensic Inspection
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.5, ease }}
              className="p-6 rounded-xl border border-border bg-background/60 backdrop-blur-sm flex flex-col justify-start gap-4 hover:border-[#ea580c]/50 transition-colors group h-full"
            >
              <div className="h-10 w-10 rounded-lg bg-muted flex items-center justify-center text-foreground group-hover:text-[#ea580c] transition-colors shrink-0">
                <ShieldAlert className="h-5 w-5 text-[#ea580c]" />
              </div>
              <div className="min-h-[28px] flex items-center">
                <h3 className="font-semibold text-lg text-foreground group-hover:text-[#ea580c] transition-colors leading-snug">
                  The Perceptual Gap
                </h3>
              </div>
              <p className="text-xs sm:text-sm text-muted-foreground font-mono leading-relaxed">
                Modern diffusion and generative adversarial networks (GANs) create imagery that easily bypasses casual human observation. Micro-artefacts exist primarily in high-frequency spectral distributions and compressed facial boundaries that require dedicated computational detection.
              </p>
            </motion.div>

            <motion.div
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: 0.1, duration: 0.5, ease }}
              className="p-6 rounded-xl border border-border bg-background/60 backdrop-blur-sm flex flex-col justify-start gap-4 hover:border-[#ea580c]/50 transition-colors group h-full"
            >
              <div className="h-10 w-10 rounded-lg bg-muted flex items-center justify-center text-foreground group-hover:text-[#ea580c] transition-colors shrink-0">
                <Fingerprint className="h-5 w-5 text-[#ea580c]" />
              </div>
              <div className="min-h-[28px] flex items-center">
                <h3 className="font-semibold text-lg text-foreground group-hover:text-[#ea580c] transition-colors leading-snug">
                  Provenance Fragility
                </h3>
              </div>
              <p className="text-xs sm:text-sm text-muted-foreground font-mono leading-relaxed">
                Metadata alone cannot prove authenticity because container headers are easily stripped or forged. Genuine verification demands simultaneous cross-examination of file structures alongside raw pixel frequency transforms.
              </p>
            </motion.div>
          </div>
        </div>

        {/* Four Pillars */}
        <div className="space-y-6 w-full">
          <div className="border-b border-border pb-4">
            <h2 className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
              METHODOLOGICAL FOUNDATIONS
            </h2>
            <p className="text-xl font-semibold text-foreground mt-1">
              The Four Pillars of Lucent Forensic Engineering
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {PILLARS.map((pillar, i) => {
              const Icon = pillar.icon
              return (
                <motion.div
                  key={pillar.title}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: i * 0.08, duration: 0.5, ease }}
                  className="p-6 rounded-xl border border-border bg-background/60 backdrop-blur-sm flex flex-col justify-start gap-4 hover:border-[#ea580c]/50 transition-colors group h-full"
                >
                  <div className="h-10 w-10 rounded-lg bg-muted flex items-center justify-center text-foreground group-hover:text-[#ea580c] transition-colors shrink-0">
                    <Icon className="h-5 w-5" />
                  </div>
                  <div className="min-h-[28px] flex items-center">
                    <h3 className="font-semibold text-lg text-foreground group-hover:text-[#ea580c] transition-colors leading-snug">
                      {pillar.title}
                    </h3>
                  </div>
                  <p className="text-xs sm:text-sm text-muted-foreground font-mono leading-relaxed">
                    {pillar.desc}
                  </p>
                </motion.div>
              )
            })}
          </div>
        </div>

        {/* Limitations & Integrity */}
        <div className="w-full p-8 rounded-2xl border border-border bg-background/80 backdrop-blur-sm space-y-4">
          <div className="flex items-center gap-2 text-[#ea580c] font-mono text-xs font-bold uppercase tracking-wider">
            <AlertTriangle className="h-4 w-4" />
            <span>Analytical Limitations & Forensic Transparency</span>
          </div>
          <p className="text-xs font-mono text-muted-foreground leading-relaxed">
            Responsible forensics requires acknowledging operational boundaries:
          </p>
          <ul className="space-y-2">
            {LIMITATIONS.map((lim, idx) => (
              <li key={idx} className="flex items-start gap-3 text-xs font-mono text-muted-foreground">
                <span className="text-[#ea580c] font-bold">›</span>
                <span>{lim}</span>
              </li>
            ))}
          </ul>
        </div>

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
              INVESTIGATE MEDIA INTEGRITY
            </h3>
            <p className="text-xs sm:text-sm font-mono text-muted-foreground">
              Submit your files for multi-domain signal extraction and evidence auditing.
            </p>
          </div>

          <button
            onClick={() => router.push('/analyze')}
            className="inline-flex items-center gap-3 bg-[#ea580c] hover:bg-[#ea580c]/90 text-white font-mono text-xs uppercase tracking-widest font-bold px-8 py-3.5 rounded-lg transition-all shadow-lg hover:shadow-[#ea580c]/20"
          >
            <span>Run a Forensic Analysis</span>
            <ArrowRight size={16} />
          </button>
        </motion.div>
      </main>

      <Footer />
    </div>
  )
}
