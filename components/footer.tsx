"use client"

import { useState, useEffect } from "react"
import { motion } from "framer-motion"
import Link from "next/link"
import {
  Activity,
  ArrowUpRight,
  ChevronUp,
  Cpu,
  Fingerprint,
  Radio,
  Sparkles,
  Waves,
} from "lucide-react"
import { AsciiRipple } from "@/components/ui/ascii-ripple"

const ease = [0.22, 1, 0.36, 1] as const

const LucentLogo = ({ className }: { className?: string }) => (
  <svg viewBox="0 0 24 24" className={className} width="20" height="20">
    <polygon 
      points="12,2 22,12 12,22 2,12"
      fill="none" 
      stroke="currentColor" 
      strokeWidth={1.5}
      strokeLinejoin="round"
    />
    <polygon 
      points="12,2 17,12 12,22 7,12"
      fill="none" 
      stroke="#ea580c" 
      strokeWidth={1.5}
      strokeLinejoin="round"
    />
    <circle cx="12" cy="12" r="2.5" fill="#ea580c" />
  </svg>
)

const TICKER_ITEMS = [
  "SYSTEM_HEARTBEAT: NORMAL",
  "PRIMARY_CORE: XCEPTION (99.8%)",
  "AUXILIARY: LUCENT-CNN (5-BLOCK RESIDUAL)",
  "SPECTRAL DOMAIN: 2D-FFT AZIMUTHAL",
  "BENCHMARK: 96.31% ACCURACY",
  "ROC-AUC: 0.9946",
  "CONTAINER BITSTREAM: EXIFTOOL INTEGRATED",
  "TEMPORAL MOTION: FARNEBACK OPTICAL FLOW",
  "STATUS: FROZEN CALIBRATION ACTIVE",
]

export function Footer() {
  const [timeString, setTimeString] = useState<string>("")

  // Live real-time UTC Clock
  useEffect(() => {
    const updateTime = () => {
      const now = new Date()
      const utc = now.toUTCString().split(" ")[4]
      const ms = String(now.getUTCMilliseconds()).padStart(3, "0")
      setTimeString(`${utc}.${ms} UTC`)
    }
    updateTime()
    const interval = setInterval(updateTime, 50)
    return () => clearInterval(interval)
  }, [])

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: "smooth" })
  }

  return (
    <footer className="relative w-full bg-background border-t border-border/40 overflow-hidden select-none">
      {/* Top Ambient Glow & Continuous Scanning Laser */}
      <div className="absolute top-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-[#ea580c]/50 to-transparent z-20" />
      <motion.div
        animate={{ x: ["-100%", "200%"] }}
        transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}
        className="absolute top-0 left-0 w-1/3 h-[2px] bg-gradient-to-r from-transparent via-[#ea580c] to-transparent blur-[1px] z-20"
      />

      {/* Interactive ASCII Ripple Grid (Hero Effect with reduced transparency) */}
      <AsciiRipple
        opacity="opacity-[0.14]"
        maskGradient="[mask-image:linear-gradient(to_bottom,transparent_0%,black_20%,black_85%,transparent_100%)]"
      />

      {/* Glowing Ambient Radial Backdrop */}
      <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[800px] h-[350px] bg-gradient-to-t from-[#ea580c]/10 via-[#ea580c]/3 to-transparent blur-3xl pointer-events-none z-0" />

      {/* Main Content Area */}
      <div className="relative z-10 max-w-7xl mx-auto px-6 pt-16 pb-8 lg:px-12 flex flex-col gap-12">
        {/* Top Ticker: Continuous Live Telemetry */}
        <div className="relative overflow-hidden py-2.5 px-4 rounded-lg border border-border/60 bg-card/60 backdrop-blur-md">
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2 shrink-0 border-r border-border/60 pr-4">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
              </span>
              <span className="text-[10px] font-mono font-bold text-foreground tracking-widest uppercase">
                TELEMETRY BUS
              </span>
            </div>

            {/* Infinite Marquee Ticker */}
            <div className="flex-1 overflow-hidden whitespace-nowrap">
              <motion.div
                animate={{ x: ["0%", "-50%"] }}
                transition={{ duration: 25, repeat: Infinity, ease: "linear" }}
                className="inline-flex gap-8 text-[11px] font-mono text-muted-foreground"
              >
                {[...TICKER_ITEMS, ...TICKER_ITEMS].map((item, idx) => (
                  <span key={idx} className="inline-flex items-center gap-2">
                    <span className="text-[#ea580c] font-bold">&bull;</span>
                    <span>{item}</span>
                  </span>
                ))}
              </motion.div>
            </div>

            <div className="hidden sm:flex items-center gap-2 shrink-0 border-l border-border/60 pl-4 text-[10px] font-mono text-muted-foreground">
              <Activity className="h-3 w-3 text-[#ea580c] animate-pulse" />
              <span className="tabular-nums font-mono">{timeString || "00:00:00.000 UTC"}</span>
            </div>
          </div>
        </div>

        {/* 4-Column High-Tech Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-10 lg:gap-8 pt-4">
          {/* Column 1: Identity & Quick Action */}
          <div className="space-y-4">
            <div className="flex items-center gap-2.5">
              <div className="p-1.5 rounded border border-[#ea580c]/40 bg-[#ea580c]/10 text-foreground flex items-center justify-center">
                <LucentLogo className="text-foreground" />
              </div>
              <span className="font-pixel text-xl font-bold tracking-tight text-foreground">
                LUCENT.AI
              </span>
            </div>
            <p className="text-xs font-mono text-muted-foreground leading-relaxed">
              Multi-signal deepfake verification suite combining spatial CNNs, 2D-FFT frequency spectra, and container metadata audits.
            </p>
            <div className="pt-2">
              <Link
                href="/analyze"
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-mono font-bold bg-[#ea580c] hover:bg-[#ea580c]/90 text-white rounded transition-colors duration-200 group shadow-lg shadow-[#ea580c]/20"
              >
                <span>LAUNCH SCANNER</span>
                <ArrowUpRight className="h-3.5 w-3.5 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 transition-transform duration-200" />
              </Link>
            </div>
          </div>

          {/* Column 2: Detection Layers */}
          <div className="space-y-3">
            <h4 className="text-xs font-mono font-bold text-foreground tracking-widest uppercase flex items-center gap-2">
              <span className="text-[#ea580c]">//</span> DETECTION STACK
            </h4>
            <ul className="space-y-2 text-xs font-mono text-muted-foreground">
              <li className="hover:text-foreground transition-colors flex items-center gap-2 cursor-pointer">
                <Cpu className="h-3.5 w-3.5 text-blue-400 shrink-0" />
                <span>Primary Xception Core (299px)</span>
              </li>
              <li className="hover:text-foreground transition-colors flex items-center gap-2 cursor-pointer">
                <Fingerprint className="h-3.5 w-3.5 text-purple-400 shrink-0" />
                <span>LucentCNN Scratch Engine</span>
              </li>
              <li className="hover:text-foreground transition-colors flex items-center gap-2 cursor-pointer">
                <Radio className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                <span>2D-FFT Azimuthal Integrator</span>
              </li>
              <li className="hover:text-foreground transition-colors flex items-center gap-2 cursor-pointer">
                <Waves className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                <span>Dense Farneback Optical Flow</span>
              </li>
            </ul>
          </div>

          {/* Column 3: Platform & Docs */}
          <div className="space-y-3">
            <h4 className="text-xs font-mono font-bold text-foreground tracking-widest uppercase flex items-center gap-2">
              <span className="text-[#ea580c]">//</span> PLATFORM
            </h4>
            <ul className="space-y-2 text-xs font-mono text-muted-foreground">
              <li>
                <Link href="/enterprise" className="hover:text-foreground transition-colors flex items-center justify-between group">
                  <span>Enterprise Fleet API</span>
                  <ArrowUpRight className="h-3 w-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                </Link>
              </li>
              <li>
                <Link href="/intelligence" className="hover:text-foreground transition-colors flex items-center justify-between group">
                  <span>Threat Intelligence</span>
                  <ArrowUpRight className="h-3 w-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                </Link>
              </li>
              <li>
                <Link href="/about" className="hover:text-foreground transition-colors flex items-center justify-between group">
                  <span>Methodology & Architecture</span>
                  <ArrowUpRight className="h-3 w-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                </Link>
              </li>
              <li>
                <a href="#forensics-matrix" className="hover:text-foreground transition-colors flex items-center justify-between group">
                  <span>Frozen Logistic Fusion</span>
                  <ArrowUpRight className="h-3 w-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                </a>
              </li>
            </ul>
          </div>

          {/* Column 4: Cryptographic Stamp */}
          <div className="space-y-3">
            <h4 className="text-xs font-mono font-bold text-foreground tracking-widest uppercase flex items-center gap-2">
              <span className="text-[#ea580c]">//</span> SYSTEM AUDIT
            </h4>
            <div className="p-3.5 rounded-lg border border-border/70 bg-card/50 backdrop-blur-sm space-y-2 font-mono text-[11px]">
              <div className="flex items-center justify-between text-muted-foreground">
                <span>BENCHMARK</span>
                <span className="text-emerald-400 font-bold">FF++ c23</span>
              </div>
              <div className="flex items-center justify-between text-muted-foreground">
                <span>ACCURACY</span>
                <span className="text-foreground font-bold">96.31%</span>
              </div>
              <div className="flex items-center justify-between text-muted-foreground">
                <span>ROC-AUC</span>
                <span className="text-[#ea580c] font-bold">0.9946</span>
              </div>
              <div className="pt-1 border-t border-border/50 text-[9px] text-muted-foreground/80 truncate">
                HASH: 8f4a2b91c0e3...51d9
              </div>
            </div>
          </div>
        </div>

        {/* ========================================================================= */}
        {/* CRAZY BIG FOOTER NAME: "LUCENT" WITH ANIMATED SCANLINE & GRADIENT SHIMMER */}
        {/* ========================================================================= */}
        <div className="relative w-full py-8 sm:py-12 my-2 flex flex-col items-center justify-center overflow-hidden">
          {/* Animated Horizontal Laser Beam Sweeping across the Big Name */}
          <motion.div
            animate={{
              y: ["-100%", "200%"],
              opacity: [0.2, 0.8, 0.2],
            }}
            transition={{
              duration: 3.5,
              repeat: Infinity,
              ease: "easeInOut",
            }}
            className="absolute inset-x-0 h-16 bg-gradient-to-b from-transparent via-[#ea580c]/15 to-transparent pointer-events-none z-10"
          />

          {/* Giant Pixel Typography */}
          <motion.h1
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.8, ease }}
            className="font-pixel text-[4.5rem] sm:text-[8.5rem] md:text-[12rem] lg:text-[16rem] xl:text-[20rem] font-bold tracking-tighter text-center leading-none select-none relative z-0 bg-gradient-to-b from-foreground via-foreground/60 to-foreground/5 bg-clip-text text-transparent hover:from-[#ea580c] hover:via-[#ea580c]/70 hover:to-foreground/20 transition-all duration-700 cursor-default"
          >
            LUCENT
          </motion.h1>

          {/* Holographic subtitle bar directly below giant text */}
          <div className="relative z-10 -mt-2 sm:-mt-6 flex items-center justify-center gap-4 text-[10px] sm:text-xs font-mono tracking-[0.25em] sm:tracking-[0.4em] text-muted-foreground uppercase">
            <span>[ MULTI-SIGNAL ]</span>
            <span className="text-[#ea580c]">&bull;</span>
            <span>[ FORENSIC CORE ]</span>
            <span className="text-[#ea580c]">&bull;</span>
            <span>[ 2026.4 ]</span>
          </div>
        </div>

        {/* Bottom Bar with Back to Top Button */}
        <div className="pt-6 border-t border-border/60 flex flex-col sm:flex-row items-center justify-between gap-4 text-[11px] font-mono text-muted-foreground">
          <div className="flex flex-col sm:flex-row items-center gap-2 sm:gap-4 text-center sm:text-left">
            <span>(C) 2026 LUCENT INTELLIGENCE CORP.</span>
            <span className="hidden sm:inline text-border">|</span>
            <span>ALL RIGHTS RESERVED</span>
          </div>

          <button
            onClick={scrollToTop}
            className="flex items-center gap-2 px-3 py-1.5 rounded-full border border-border/70 bg-card/60 hover:bg-card hover:border-[#ea580c]/60 text-muted-foreground hover:text-foreground transition-all duration-300 group cursor-pointer shadow-sm"
          >
            <span className="text-[10px] tracking-widest uppercase">BACK TO TOP</span>
            <ChevronUp className="h-3.5 w-3.5 text-[#ea580c] group-hover:-translate-y-0.5 transition-transform duration-200" />
          </button>
        </div>
      </div>
    </footer>
  )
}
