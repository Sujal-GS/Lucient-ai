"use client"

import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { motion } from "framer-motion"
import { useRouter } from "next/navigation"
import { 
  ShieldCheck, 
  Search, 
  Newspaper, 
  Building2, 
  FileText, 
  Users, 
  ArrowRight, 
  AlertCircle
} from "lucide-react"

const ease = [0.22, 1, 0.36, 1] as const

const USE_CASES = [
  {
    icon: ShieldCheck,
    title: "Media Verification",
    description:
      "Rapid cross-examination of user-submitted video and image assets against spatial, frequency, and container indicators to detect synthetic manipulation.",
  },
  {
    icon: Search,
    title: "Digital Investigations",
    description:
      "Deep forensic artifact breakdown, EXIF header verification, and per-frame confidence tracking for open-source intelligence (OSINT) and research analysts.",
  },
  {
    icon: Newspaper,
    title: "Newsroom & Content Triage",
    description:
      "Editorial verification workflows for breaking footage and viral digital media before syndication, surfacing conflicting detector signals transparently.",
  },
  {
    icon: Building2,
    title: "Corporate Risk Review",
    description:
      "Mitigation of executive impersonation, synthetic identity attacks, and brand-targeted deepfakes through multi-layered signal inspection.",
  },
  {
    icon: FileText,
    title: "Evidence Documentation",
    description:
      "Exportable, cryptographically signed PDF dossiers (Form 2026-F) with SHA-256 integrity seals, detector scorecards, and methodology records.",
  },
  {
    icon: Users,
    title: "Human-in-the-Loop Forensics",
    description:
      "Automated evidence extraction engineered to support human expert judgment and editorial review rather than attempting black-box autonomous rulings.",
  },
]

const WORKFLOW_STEPS = [
  {
    step: "01",
    title: "Ingestion & Container Integrity",
    desc: "Cryptographic SHA-256 hashing, EXIF metadata extraction, container codec parsing, and resolution profile verification.",
  },
  {
    step: "02",
    title: "Multi-Domain Signal Extraction",
    desc: "Parallel execution across primary neural visual analysis (Xception), custom scratch CNN, 2D FFT spectral analysis, and temporal coherence.",
  },
  {
    step: "03",
    title: "Calibrated Fusion & Dossier Generation",
    desc: "Statistically calibrated logistic fusion, detector disagreement surfacing, and structured audit dossier generation.",
  },
]

export default function EnterprisePage() {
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
            Professional Workflows & Verification
          </motion.div>

          <motion.h1
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1, ease }}
            className="font-pixel text-4xl sm:text-5xl lg:text-6xl text-foreground tracking-tight"
          >
            ENTERPRISE FORENSICS
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2, ease }}
            className="text-base sm:text-lg text-muted-foreground font-mono leading-relaxed"
          >
            Built to support analysts, investigators, and organizations working with uncertain digital media.
          </motion.p>
        </div>

        {/* Use Cases Grid */}
        <div className="space-y-6 w-full">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-2 border-b border-border pb-4">
            <div>
              <h2 className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
                APPLICATION DOMAINS
              </h2>
              <p className="text-xl font-semibold text-foreground mt-1">
                Forensic Solutions for Critical Decisions
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground">
              6 Supported Workflow Archetypes
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {USE_CASES.map((uc, i) => {
              const Icon = uc.icon
              return (
                <motion.div
                  key={uc.title}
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
                      {uc.title}
                    </h3>
                  </div>
                  <p className="text-xs sm:text-sm text-muted-foreground font-mono leading-relaxed">
                    {uc.description}
                  </p>
                </motion.div>
              )
            })}
          </div>
        </div>

        {/* Technical Integration Lifecycle */}
        <motion.div
          initial={{ opacity: 0, scale: 0.98 }}
          whileInView={{ opacity: 1, scale: 1 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, ease }}
          className="w-full p-8 rounded-2xl border border-border bg-background/80 backdrop-blur-sm space-y-8"
        >
          <div className="space-y-2">
            <h2 className="font-mono text-xs uppercase tracking-widest text-[#ea580c] font-bold">
              VERIFICATION PIPELINE
            </h2>
            <h3 className="text-2xl font-bold text-foreground">
              Structured Evidence Lifecycle
            </h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {WORKFLOW_STEPS.map((step) => (
              <div key={step.step} className="p-5 rounded-xl border border-border/80 bg-muted/20 flex flex-col justify-start gap-3 h-full">
                <span className="font-pixel text-2xl text-[#ea580c] font-bold">
                  {step.step}
                </span>
                <div className="min-h-[28px] flex items-center">
                  <h4 className="font-semibold text-foreground text-sm font-mono leading-snug">
                    {step.title}
                  </h4>
                </div>
                <p className="text-xs text-muted-foreground font-mono leading-relaxed">
                  {step.desc}
                </p>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Forensic Guardrails Box */}
        <div className="w-full p-6 rounded-xl border border-amber-500/30 bg-amber-500/5 flex items-start gap-4">
          <AlertCircle className="h-6 w-6 text-amber-500 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-mono text-xs font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400">
              Integrity & Forensic Standard
            </h4>
            <p className="text-xs font-mono text-muted-foreground leading-relaxed">
              Lucent.AI does not claim 100% detection guarantees, legal certification, or automated court admissibility. It provides probabilistic technical indicators and signal telemetry designed to empower human analysts and investigators.
            </p>
          </div>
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
              READY TO INVESTIGATE?
            </h3>
            <p className="text-xs sm:text-sm font-mono text-muted-foreground">
              Submit digital video or image media to run through the multi-signal forensic verification pipeline.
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
