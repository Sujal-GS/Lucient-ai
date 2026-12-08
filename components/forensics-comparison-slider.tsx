"use client"

import { useState, useRef, useCallback, useEffect } from "react"
import { motion, AnimatePresence } from "framer-motion"
import {
  Scan,
  Layers,
  Sparkles,
  AlertTriangle,
  CheckCircle,
  Eye,
  Sliders,
  Flame,
  ShieldAlert,
  ChevronLeft,
  ChevronRight,
  Fingerprint,
  ChevronDown,
} from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"

interface ManipulationMode {
  id: string
  name: string
  dataset: string
  type: string
  score: number
  riskTier: "CRITICAL" | "HIGH"
  primaryArtifact: string
  fftAnomaly: string
  cnnAgreement: string
  realDetails: {
    resolution: string
    fps: string
    codec: string
    camera: string
  }
  fakeDetails: {
    syntheticEngine: string
    faceCropScore: string
    boundaryAnomaly: string
    temporalFlicker: string
  }
}

const MODES: ManipulationMode[] = [
  {
    id: "deepfakes",
    name: "Deepfakes (Autoencoder)",
    dataset: "FaceForensics++ c23",
    type: "Latent Autoencoder Reenactment",
    score: 99.9,
    riskTier: "CRITICAL",
    primaryArtifact: "Boundary gradient blurring & eyelid phase discontinuity",
    fftAnomaly: "Checkerboard upsampling frequency ring (48 kHz)",
    cnnAgreement: "97.4% (Agree)",
    realDetails: {
      resolution: "1920×1080",
      fps: "29.97 fps",
      codec: "AVC / H.264 High@L4.1",
      camera: "Sony α7S III (Natural Sensor Noise)",
    },
    fakeDetails: {
      syntheticEngine: "Dual-Encoder Shared Latent",
      faceCropScore: "99.9% Fake (Xception Core)",
      boundaryAnomaly: "3.8px Edge Alpha Feathering",
      temporalFlicker: "High Variance across frame pairs",
    },
  },
  {
    id: "faceswap",
    name: "FaceSwap (3D Morph)",
    dataset: "FaceForensics++ c23",
    type: "3D Landmark Geometric Replacement",
    score: 98.3,
    riskTier: "CRITICAL",
    primaryArtifact: "Specular corneal reflections & boundary skin-tone mismatch",
    fftAnomaly: "Radial decay gradient slope anomaly (3.12)",
    cnnAgreement: "98.3% (Agree)",
    realDetails: {
      resolution: "1920×1080",
      fps: "30.00 fps",
      codec: "H.264 / MPEG-4 AVC",
      camera: "Canon EOS C300 Mark III",
    },
    fakeDetails: {
      syntheticEngine: "3D Mesh Landmark Warp",
      faceCropScore: "100.0% Fake (Xception Core)",
      boundaryAnomaly: "Jawline Landmark Discrepancy",
      temporalFlicker: "Moderate Coherence Drop (0.41)",
    },
  },
  {
    id: "face2face",
    name: "Face2Face (Expression Transfer)",
    dataset: "FaceForensics++ c23",
    type: "Real-Time Facial Reenactment",
    score: 97.5,
    riskTier: "CRITICAL",
    primaryArtifact: "Mouth cavity texture blurring & eyebrow landmark jitter",
    fftAnomaly: "High-frequency band suppression (-14.2 dB)",
    cnnAgreement: "59.2% (Agree)",
    realDetails: {
      resolution: "1920×1080",
      fps: "25.00 fps",
      codec: "ProRes 422 / AVC",
      camera: "ARRI Alexa Mini LF",
    },
    fakeDetails: {
      syntheticEngine: "Monocular Real-Time Tracker",
      faceCropScore: "100.0% Fake (Xception Core)",
      boundaryAnomaly: "Mouth Cavity Resolution Drop",
      temporalFlicker: "Eyebrow Jitter Ratio: 2.84",
    },
  },
  {
    id: "neuraltextures",
    name: "NeuralTextures (Neural Render)",
    dataset: "FaceForensics++ c23",
    type: "Dynamic Neural Texture Synthesis",
    score: 99.6,
    riskTier: "CRITICAL",
    primaryArtifact: "Micro-expression texture over-smoothing & pore erasure",
    fftAnomaly: "Synthetic harmonic peaks in spectral centroid",
    cnnAgreement: "99.6% (Agree)",
    realDetails: {
      resolution: "1920×1080",
      fps: "29.97 fps",
      codec: "AVC / H.264",
      camera: "RED Monstro 8K (Downsampled)",
    },
    fakeDetails: {
      syntheticEngine: "Neural Texture Pipeline (Deferred)",
      faceCropScore: "100.0% Fake (Xception Core)",
      boundaryAnomaly: "High-Frequency Pore Loss",
      temporalFlicker: "Temporal Flow Jitter: 3.12",
    },
  },
]

export function ForensicsComparisonSlider() {
  const [activeMode, setActiveMode] = useState<ManipulationMode>(MODES[0])
  const [sliderPosition, setSliderPosition] = useState<number>(50)
  const [showHeatmap, setShowHeatmap] = useState<boolean>(true)
  const [isDragging, setIsDragging] = useState<boolean>(false)
  const containerRef = useRef<HTMLDivElement>(null)

  const handleMove = useCallback(
    (clientX: number) => {
      if (!containerRef.current) return
      const rect = containerRef.current.getBoundingClientRect()
      const x = clientX - rect.left
      const percent = Math.max(5, Math.min(95, (x / rect.width) * 100))
      setSliderPosition(percent)
    },
    []
  )

  const handleMouseDown = () => setIsDragging(true)
  const handleTouchStart = () => setIsDragging(true)

  useEffect(() => {
    const handleMouseUp = () => setIsDragging(false)
    const handleMouseMove = (e: MouseEvent) => {
      if (isDragging) handleMove(e.clientX)
    }
    const handleTouchMove = (e: TouchEvent) => {
      if (isDragging && e.touches[0]) handleMove(e.touches[0].clientX)
    }

    if (isDragging) {
      window.addEventListener("mousemove", handleMouseMove)
      window.addEventListener("mouseup", handleMouseUp)
      window.addEventListener("touchmove", handleTouchMove)
      window.addEventListener("touchend", handleMouseUp)
    }
    return () => {
      window.removeEventListener("mousemove", handleMouseMove)
      window.removeEventListener("mouseup", handleMouseUp)
      window.removeEventListener("touchmove", handleTouchMove)
      window.removeEventListener("touchend", handleMouseUp)
    }
  }, [isDragging, handleMove])

  return (
    <section id="comparison-slider" className="relative w-full px-6 py-20 lg:px-12 bg-gradient-to-b from-transparent via-background/60 to-background">
      {/* Top glowing ambient gradient bridge instead of a hard line */}
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-3/4 max-w-4xl h-px bg-gradient-to-r from-transparent via-[#ea580c]/50 to-transparent" />
      <div className="absolute -top-16 left-1/2 -translate-x-1/2 w-96 h-32 bg-[#ea580c]/5 blur-3xl pointer-events-none rounded-full" />

      <div className="max-w-6xl mx-auto flex flex-col gap-10">
        {/* Header */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-6 border-b border-border">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <span className="text-[11px] font-mono tracking-widest text-[#ea580c] uppercase font-bold">
                {"// INTERACTIVE FORENSIC COMPARISON"}
              </span>
              <Badge variant="outline" className="text-[10px] font-mono px-2 py-0.5 border-[#ea580c]/40 text-[#ea580c]">
                GROUND TRUTH VS FAKE
              </Badge>
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold font-mono tracking-tight text-foreground uppercase">
              Real vs. Manipulated Split-View
            </h2>
            <p className="text-sm text-muted-foreground font-mono max-w-2xl">
              Drag the interactive divider to inspect how Lucent.AI isolates synthetic boundaries, landmark distortions, and spectral GAN artifacts across FaceForensics++ benchmarks.
            </p>
          </div>

          {/* Heatmap Toggle */}
          <div className="flex items-center gap-2">
            <Button
              variant={showHeatmap ? "default" : "outline"}
              size="sm"
              onClick={() => setShowHeatmap(!showHeatmap)}
              className={`text-xs font-mono gap-1.5 h-8 ${
                showHeatmap
                  ? "bg-[#ea580c] hover:bg-[#ea580c]/90 text-white"
                  : "border-border text-muted-foreground hover:text-foreground"
              }`}
            >
              <Flame className="h-3.5 w-3.5" />
              <span>{showHeatmap ? "Heatmap: Active" : "Heatmap: Off"}</span>
            </Button>
          </div>
        </div>

        {/* Manipulation Tabs */}
        <div className="flex flex-wrap items-center gap-2 p-1.5 rounded-lg border border-border bg-muted/30">
          {MODES.map((mode) => {
            const isSelected = activeMode.id === mode.id
            return (
              <button
                key={mode.id}
                onClick={() => setActiveMode(mode)}
                className={`px-3 py-1.5 rounded-md text-xs font-mono font-medium transition-all duration-200 flex items-center gap-2 ${
                  isSelected
                    ? "bg-[#ea580c] text-white shadow-sm"
                    : "text-muted-foreground hover:text-foreground hover:bg-muted/50"
                }`}
              >
                <span>{mode.name}</span>
                <span
                  className={`text-[10px] px-1.5 py-0.2 rounded font-mono ${
                    isSelected ? "bg-black/30 text-white" : "bg-muted text-muted-foreground"
                  }`}
                >
                  {mode.score}%
                </span>
              </button>
            )
          })}
        </div>

        {/* Interactive Comparison Split Frame */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Main Visualizer (8 cols) */}
          <div className="lg:col-span-8 flex flex-col gap-4">
            <div
              ref={containerRef}
              onMouseDown={handleMouseDown}
              onTouchStart={handleTouchStart}
              className="relative w-full h-[360px] sm:h-[440px] rounded-lg border-2 border-foreground overflow-hidden select-none cursor-ew-resize bg-black"
            >
              {/* Left Side: Real Frame Representation */}
              <div className="absolute inset-0 bg-[#090d16] flex flex-col items-center justify-center p-6 text-center">
                {/* Cyber Grid Pattern for Real Media */}
                <div
                  className="absolute inset-0 opacity-15"
                  style={{
                    backgroundImage:
                      "radial-gradient(#38bdf8 1px, transparent 1px), radial-gradient(#38bdf8 1px, #090d16 1px)",
                    backgroundSize: "24px 24px",
                    backgroundPosition: "0 0, 12px 12px",
                  }}
                />

                {/* Facial Landmark & Sensor HUD (Real) */}
                <div className="relative z-10 w-52 h-64 border border-emerald-500/40 rounded-xl p-4 flex flex-col justify-between bg-emerald-500/5 backdrop-blur-[2px]">
                  <div className="flex items-center justify-between text-[10px] font-mono text-emerald-400">
                    <span className="flex items-center gap-1 font-bold">
                      <CheckCircle className="h-3 w-3" /> GENUINE CAMERA
                    </span>
                    <span>RAW-ISO 400</span>
                  </div>

                  {/* Facial Mesh Silhouette */}
                  <div className="flex-1 flex flex-col items-center justify-center gap-2">
                    <div className="w-24 h-32 border border-dashed border-emerald-400/50 rounded-full flex items-center justify-center relative">
                      <div className="w-16 h-8 border-b border-emerald-400/40 rounded-full" />
                      <div className="absolute top-8 left-4 w-2.5 h-2.5 rounded-full bg-emerald-400/40" />
                      <div className="absolute top-8 right-4 w-2.5 h-2.5 rounded-full bg-emerald-400/40" />
                    </div>
                    <span className="text-[10px] font-mono text-emerald-400/90 font-medium">
                      Natural Biological Variance
                    </span>
                  </div>

                  <div className="text-[9px] font-mono text-emerald-400/70 text-left border-t border-emerald-500/20 pt-2 space-y-0.5">
                    <div>Pore Spectral: Coherent</div>
                    <div>Noise Floor: Sensor Homogeneous</div>
                  </div>
                </div>

                {/* Left Floating Badge */}
                <div className="absolute top-4 left-4 z-20">
                  <Badge className="bg-emerald-600/90 text-white font-mono text-[11px] px-2.5 py-1">
                    GROUND TRUTH: REAL
                  </Badge>
                </div>
              </div>

              {/* Right Side: Manipulated Frame Representation (Clipped) */}
              <div
                className="absolute inset-0 bg-[#160b09] flex flex-col items-center justify-center p-6 text-center"
                style={{ clipPath: `inset(0 0 0 ${sliderPosition}%)` }}
              >
                {/* Cyber Grid Pattern for Fake Media */}
                <div
                  className="absolute inset-0 opacity-20"
                  style={{
                    backgroundImage:
                      "radial-gradient(#ea580c 1px, transparent 1px), radial-gradient(#ea580c 1px, #160b09 1px)",
                    backgroundSize: "24px 24px",
                    backgroundPosition: "0 0, 12px 12px",
                  }}
                />

                {/* Heatmap Overlay */}
                {showHeatmap && (
                  <div className="absolute inset-0 bg-gradient-to-tr from-[#ea580c]/25 via-red-600/20 to-transparent pointer-events-none" />
                )}

                {/* Facial Landmark & Anomaly HUD (Manipulated) */}
                <div className="relative z-10 w-52 h-64 border border-[#ea580c]/70 rounded-xl p-4 flex flex-col justify-between bg-[#ea580c]/10 backdrop-blur-[2px] shadow-lg shadow-red-500/10">
                  <div className="flex items-center justify-between text-[10px] font-mono text-[#ea580c]">
                    <span className="flex items-center gap-1 font-bold">
                      <ShieldAlert className="h-3 w-3" /> SYNTHETIC ARTIFACT
                    </span>
                    <span>{activeMode.score}% FAKE</span>
                  </div>

                  {/* Fake Face Mesh with Error Zones */}
                  <div className="flex-1 flex flex-col items-center justify-center gap-2">
                    <div className="w-24 h-32 border border-[#ea580c] rounded-full flex items-center justify-center relative bg-[#ea580c]/15">
                      {/* Boundary error highlight */}
                      <div className="absolute inset-0 border-2 border-dashed border-red-500 rounded-full animate-pulse" />
                      <div className="w-16 h-8 border-b-2 border-red-500 rounded-full" />
                      <div className="absolute top-8 left-4 w-3 h-3 rounded-full bg-red-500" />
                      <div className="absolute top-8 right-4 w-3 h-3 rounded-full bg-red-500" />
                    </div>
                    <span className="text-[10px] font-mono text-[#ea580c] font-bold">
                      {activeMode.primaryArtifact.slice(0, 28)}...
                    </span>
                  </div>

                  <div className="text-[9px] font-mono text-red-400 text-left border-t border-[#ea580c]/30 pt-2 space-y-0.5">
                    <div>FFT Anomaly: High Ring</div>
                    <div>Phase Jitter: Discontinuous</div>
                  </div>
                </div>

                {/* Right Floating Badge */}
                <div className="absolute top-4 right-4 z-20">
                  <Badge className="bg-[#ea580c] text-white font-mono text-[11px] px-2.5 py-1">
                    MANIPULATED: {activeMode.name.split(" ")[0].toUpperCase()}
                  </Badge>
                </div>
              </div>

              {/* Draggable Divider Line */}
              <div
                className="absolute top-0 bottom-0 w-1 bg-white shadow-2xl z-30 pointer-events-none"
                style={{ left: `${sliderPosition}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 bg-foreground text-background rounded-full border-2 border-white flex items-center justify-center shadow-lg">
                  <Sliders className="h-4 w-4" />
                </div>
              </div>

              {/* Bottom Instruction Bar */}
              <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 pointer-events-none">
                <span className="text-[10px] font-mono bg-black/70 text-white/90 px-3 py-1 rounded-full backdrop-blur-sm border border-white/20">
                  &larr; Drag slider left/right to compare &rarr;
                </span>
              </div>
            </div>

            {/* Slider telemetry caption */}
            <div className="flex items-center justify-between text-xs font-mono text-muted-foreground px-1">
              <span>Benchmark Dataset: {activeMode.dataset}</span>
              <span>Split: {Math.round(sliderPosition)}% Real / {100 - Math.round(sliderPosition)}% Manipulated</span>
            </div>
          </div>

          {/* Telemetry & Forensic Findings Card (4 cols) */}
          <div className="lg:col-span-4 space-y-4">
            <div className="p-5 rounded-lg border border-border bg-card/60 backdrop-blur-sm space-y-4 font-mono">
              <div className="flex items-center justify-between pb-3 border-b border-border">
                <span className="text-xs font-semibold text-foreground uppercase tracking-wider">
                  Telemetry & Audit
                </span>
                <Badge className="bg-[#ea580c] text-white text-[10px]">
                  {activeMode.riskTier} RISK
                </Badge>
              </div>

              {/* Score HUD */}
              <div className="space-y-1.5">
                <div className="text-[11px] text-muted-foreground uppercase">
                  Calibrated Manipulation Score
                </div>
                <div className="text-3xl font-bold tracking-tight text-foreground flex items-baseline gap-2">
                  <span>{activeMode.score}%</span>
                  <span className="text-xs text-[#ea580c] font-normal">
                    (Extreme Confidence)
                  </span>
                </div>
              </div>

              {/* Detection Findings Breakdown */}
              <div className="space-y-2.5 pt-2 text-xs">
                <div className="p-2.5 rounded bg-muted/40 border border-border/40 space-y-1">
                  <div className="text-foreground font-semibold flex items-center gap-1.5 text-[11px]">
                    <Scan className="h-3.5 w-3.5 text-blue-400" /> Primary Spatial Anomaly
                  </div>
                  <p className="text-[11px] text-muted-foreground leading-relaxed">
                    {activeMode.primaryArtifact}
                  </p>
                </div>

                <div className="p-2.5 rounded bg-muted/40 border border-border/40 space-y-1">
                  <div className="text-foreground font-semibold flex items-center gap-1.5 text-[11px]">
                    <Layers className="h-3.5 w-3.5 text-emerald-400" /> Spectral Frequency Profile
                  </div>
                  <p className="text-[11px] text-muted-foreground leading-relaxed">
                    {activeMode.fftAnomaly}
                  </p>
                </div>

                <div className="p-2.5 rounded bg-muted/40 border border-border/40 space-y-1">
                  <div className="text-foreground font-semibold flex items-center gap-1.5 text-[11px]">
                    <Fingerprint className="h-3.5 w-3.5 text-purple-400" /> Scratch LucentCNN Cross-Check
                  </div>
                  <p className="text-[11px] text-muted-foreground leading-relaxed">
                    Agreement: <strong className="text-foreground">{activeMode.cnnAgreement}</strong>
                  </p>
                </div>
              </div>

              <div className="pt-2">
                <a href="/analyze">
                  <Button className="w-full text-xs font-mono bg-[#ea580c] hover:bg-[#ea580c]/90 text-white">
                    Inspect Custom File in Live Tool &rarr;
                  </Button>
                </a>
              </div>
            </div>
          </div>
        </div>

        {/* Dynamic Scroll Transition to Pipeline Architecture */}
        <div className="flex flex-col items-center pt-4">
          <div
            onClick={() => {
              const el = document.getElementById("pipeline-flow")
              if (el) el.scrollIntoView({ behavior: "smooth" })
            }}
            className="flex items-center gap-2 px-3.5 py-1.5 rounded-full border border-border/70 bg-card/60 backdrop-blur-md text-[11px] font-mono text-muted-foreground hover:text-foreground hover:border-[#ea580c]/60 hover:bg-card transition-all duration-300 cursor-pointer select-none group shadow-sm"
          >
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#ea580c] opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-[#ea580c]" />
            </span>
            <span className="tracking-widest uppercase text-[10px]">VIEW 4-STAGE PIPELINE ARCHITECTURE</span>
            <ChevronDown className="w-3.5 h-3.5 text-[#ea580c] group-hover:translate-y-0.5 transition-transform duration-200" />
          </div>
        </div>
      </div>
    </section>
  )
}

