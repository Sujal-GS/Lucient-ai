"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { Navbar } from "@/components/navbar"
import { Footer } from "@/components/footer"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from "@/components/ui/dialog"
import { Accordion, AccordionItem, AccordionTrigger, AccordionContent } from "@/components/ui/accordion"
import {
  Upload,
  ShieldAlert,
  ShieldCheck,
  CheckCircle,
  Activity,
  FileText,
  Fingerprint,
  Download,
  RotateCcw,
  AlertTriangle,
  HelpCircle,
  VideoOff,
  ScanSearch,
  Info,
  Copy,
  Check,
} from "lucide-react"
import { motion } from "framer-motion"
import { analyzeMedia, ApiRequestError, reportUrl, exifReportUrl } from "@/lib/api"
import type { AnalysisResult } from "@/lib/types"
import {
  evidenceBadgeVariant,
  evidenceStatus,
  formatBytes,
  multimodalStatusLabel,
  SIGNAL_DISPLAY_NAME,
  tierBadgeVariant,
  tierMeta,
} from "@/lib/risk"

type Status = "idle" | "uploading" | "processing" | "complete" | "error"

const ACCEPTED_EXTENSIONS = ["mp4", "mov", "avi", "mkv", "webm", "m4v", "jpg", "jpeg", "png", "webp"]
const ACCEPT_ATTR = ACCEPTED_EXTENSIONS.map((e) => `.${e}`).join(",")
const MAX_SIZE_MB = 150

function validateFile(file: File): string | null {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? ""
  if (!ACCEPTED_EXTENSIONS.includes(ext)) {
    return `Unsupported format ".${ext}". Supported: ${ACCEPTED_EXTENSIONS.join(", ").toUpperCase()}.`
  }
  if (file.size > MAX_SIZE_MB * 1024 * 1024) {
    return `File exceeds the ${MAX_SIZE_MB} MB limit.`
  }
  return null
}

function MediaVideoPreview({
  src,
  filename,
}: {
  src: string
  filename: string | null
}) {
  const [unplayable, setUnplayable] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)

  useEffect(() => {
    setUnplayable(false)
    let timer: NodeJS.Timeout
    const video = videoRef.current
    if (!video) return

    if (video.readyState >= 1) {
      setUnplayable(false)
      return
    }

    const onLoaded = () => {
      clearTimeout(timer)
      setUnplayable(false)
    }

    const onError = () => {
      clearTimeout(timer)
      setUnplayable(true)
    }

    video.addEventListener("loadedmetadata", onLoaded)
    video.addEventListener("error", onError)

    // Give mounted video up to 6 seconds after rendering to load metadata
    timer = setTimeout(() => {
      if (videoRef.current && videoRef.current.readyState < 1) {
        setUnplayable(true)
      }
    }, 6000)

    return () => {
      clearTimeout(timer)
      video.removeEventListener("loadedmetadata", onLoaded)
      video.removeEventListener("error", onError)
    }
  }, [src])

  if (unplayable) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 w-[420px] max-w-full h-64 text-center px-6">
        <VideoOff className="h-10 w-10 text-muted-foreground" />
        <div>
          <p className="text-sm font-mono text-muted-foreground">
            Preview not available for this file
          </p>
          <p className="text-xs text-muted-foreground/70 mt-1 truncate max-w-[360px]">
            {filename}
          </p>
        </div>
        <p className="text-xs text-muted-foreground/60 max-w-xs">
          Your browser can&apos;t play this video&apos;s format, but analysis is unaffected —
          the forensic pipeline reads the file independently of browser playback support.
        </p>
      </div>
    )
  }

  return (
    <video
      ref={videoRef}
      src={src}
      controls
      playsInline
      preload="metadata"
      className="max-h-96 max-w-full rounded-lg"
    />
  )
}

export default function AnalyzePage() {
  const [status, setStatus] = useState<Status>("idle")
  const [dragActive, setDragActive] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [previewKind, setPreviewKind] = useState<"image" | "video" | null>(null)
  const [previewFilename, setPreviewFilename] = useState<string | null>(null)
  const [exifOpen, setExifOpen] = useState(false)
  const [copiedExif, setCopiedExif] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const copyExifToClipboard = useCallback(() => {
    if (!result?.exif) return
    let text = `====================================================\n`
    text += `LUCENT.AI - EXIF & TECHNICAL METADATA AUDIT\n`
    text += `Case ID: ${result.case_id}\n`
    text += `File: ${result.file.filename} (${result.file.mime_type || "unknown"})\n`
    text += `Size: ${formatBytes(result.file.size)}\n`
    text += `SHA-256: ${result.file.sha256}\n`
    text += `ExifTool Version: ${result.exif.exiftool_version || "N/A"}\n`
    text += `====================================================\n\n`

    if (result.exif.key_info && Object.keys(result.exif.key_info).length > 0) {
      text += `--- KEY INFORMATION ---\n`
      for (const [k, v] of Object.entries(result.exif.key_info)) {
        text += `${k.padEnd(26)}: ${String(v)}\n`
      }
      text += `\n`
    }

    if (result.exif.groups) {
      for (const [grp, fields] of Object.entries(result.exif.groups)) {
        text += `--- [${grp.toUpperCase()}] ---\n`
        for (const [k, v] of Object.entries(fields)) {
          const valStr = Array.isArray(v) ? v.join(", ") : String(v)
          text += `${k.padEnd(30)}: ${valStr}\n`
        }
        text += `\n`
      }
    }

    navigator.clipboard.writeText(text).then(() => {
      setCopiedExif(true)
      setTimeout(() => setCopiedExif(false), 2500)
    })
  }, [result])

  useEffect(() => {
    window.scrollTo(0, 0)
  }, [])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const runAnalysis = useCallback((file: File) => {
    const validationError = validateFile(file)
    if (validationError) {
      setError(validationError)
      setStatus("error")
      return
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl)
    const ext = file.name.split(".").pop()?.toLowerCase() ?? ""
    setPreviewKind(["mp4", "mov", "avi", "mkv", "webm", "m4v"].includes(ext) ? "video" : "image")
    setPreviewFilename(file.name)
    setPreviewUrl(URL.createObjectURL(file))

    setStatus("uploading")
    setUploadProgress(0)
    setError(null)

    analyzeMedia(file, (pct) => {
      setUploadProgress(pct)
      if (pct >= 100) setStatus("processing")
    })
      .then((res) => {
        setResult(res)
        setStatus("complete")
      })
      .catch((err: unknown) => {
        const message = err instanceof ApiRequestError ? err.message : "Unable to complete analysis. Please try again."
        setError(message)
        setStatus("error")
      })
  }, [previewUrl])

  const handleFileSelected = (file: File | null | undefined) => {
    if (file) runAnalysis(file)
  }

  const reset = () => {
    setStatus("idle")
    setResult(null)
    setError(null)
    setUploadProgress(0)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(null)
    setPreviewKind(null)
    setPreviewFilename(null)
    setExifOpen(false)
    window.scrollTo({ top: 0, behavior: "instant" })
    requestAnimationFrame(() => {
      window.scrollTo({ top: 0, behavior: "smooth" })
    })
  }

  const tier = result?.risk.tier ?? "LOW"
  const meta = tierMeta(tier)
  const isHighRisk = tier === "HIGH" || tier === "CRITICAL"
  const isInconclusive = tier === "INCONCLUSIVE"

  return (
    <div className="min-h-screen dot-grid-bg flex flex-col">
      <Navbar />

      <main className="flex-1 flex flex-col items-center p-6 lg:p-12">
        <div className="w-full max-w-5xl space-y-8">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
            className="flex flex-col gap-2 mt-8"
          >
            <h1 className="font-pixel text-3xl md:text-4xl text-foreground">ANALYSIS ENGINE</h1>
            <p className="text-muted-foreground font-mono text-sm">
              Upload media for automated forensic risk assessment and provenance analysis.
            </p>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, delay: 0.1, ease: [0.22, 1, 0.36, 1] }}
          >
            {status === "idle" && (
              <Card
                className={`border-dashed border-2 bg-background/50 backdrop-blur-sm transition-colors ${
                  dragActive ? "border-[#ea580c]" : "border-muted-foreground/30"
                }`}
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragActive(true)
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragActive(false)
                  handleFileSelected(e.dataTransfer.files?.[0])
                }}
              >
                <CardContent
                  className="flex flex-col items-center justify-center py-32 gap-6 cursor-pointer"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={ACCEPT_ATTR}
                    className="hidden"
                    onChange={(e) => handleFileSelected(e.target.files?.[0])}
                  />
                  <div className="h-20 w-20 rounded-full bg-muted flex items-center justify-center">
                    <Upload className="h-10 w-10 text-muted-foreground" />
                  </div>
                  <div className="text-center space-y-2">
                    <h3 className="text-2xl font-semibold">Upload media file</h3>
                    <p className="text-sm text-muted-foreground max-w-xs mx-auto">
                      Drag and drop a video or image file here, or click to browse. Max size {MAX_SIZE_MB}MB.
                    </p>
                  </div>
                  <Button
                    size="lg"
                    className="font-mono mt-4"
                    onClick={(e) => {
                      e.stopPropagation()
                      fileInputRef.current?.click()
                    }}
                  >
                    Select File
                  </Button>
                </CardContent>
              </Card>
            )}

            {status === "uploading" && (
              <Card className="bg-background/80 backdrop-blur-sm border-border">
                <CardContent className="flex flex-col items-center justify-center py-32 gap-8">
                  <Upload className="h-16 w-16 text-[#ea580c] animate-pulse" />
                  <div className="w-full max-w-md space-y-4 text-center">
                    <h3 className="text-xl font-semibold text-foreground">Uploading media…</h3>
                    <Progress value={uploadProgress} className="h-2" />
                    <p className="text-sm font-mono text-muted-foreground">{uploadProgress}% uploaded</p>
                  </div>
                </CardContent>
              </Card>
            )}

            {status === "processing" && (
              <Card className="bg-background/80 backdrop-blur-sm border-border">
                <CardContent className="flex flex-col items-center justify-center py-32 gap-8">
                  <div className="relative">
                    <Activity className="h-16 w-16 text-[#ea580c] animate-pulse" />
                    <div className="absolute inset-0 border-4 border-[#ea580c] rounded-full animate-ping opacity-20"></div>
                  </div>
                  <div className="w-full max-w-md space-y-2 text-center">
                    <h3 className="text-xl font-semibold animate-pulse text-foreground">Running forensic analysis…</h3>
                    <p className="text-sm font-mono text-muted-foreground">
                      Visual · Frequency · Provenance · Evidence Fusion
                    </p>
                    <p className="text-xs text-muted-foreground pt-2">
                      This can take from a few seconds to a couple of minutes depending on media length.
                    </p>
                  </div>
                </CardContent>
              </Card>
            )}

            {status === "error" && (
              <Card className="bg-background/80 backdrop-blur-sm border-destructive/30">
                <CardContent className="flex flex-col items-center justify-center py-24 gap-6">
                  <AlertTriangle className="h-14 w-14 text-destructive" />
                  <div className="text-center space-y-2 max-w-md">
                    <h3 className="text-xl font-semibold text-foreground">Analysis failed</h3>
                    <p className="text-sm text-muted-foreground">{error}</p>
                  </div>
                  <Button variant="outline" className="font-mono" onClick={reset}>
                    <RotateCcw className="h-4 w-4 mr-2" /> Try Again
                  </Button>
                </CardContent>
              </Card>
            )}

            {status === "complete" && result && (
              <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-700">
                <div className="flex flex-col md:flex-row justify-between items-start md:items-end gap-4 border-b border-border pb-4 mt-8">
                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <FileText className="h-4 w-4 text-muted-foreground" />
                      <span className="font-mono text-sm text-muted-foreground">Case ID:</span>
                      <span className="font-mono text-sm font-bold text-foreground">{result.case_id}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <Fingerprint className="h-4 w-4 text-muted-foreground" />
                      <span className="font-mono text-sm text-muted-foreground">SHA-256:</span>
                      <span className="font-mono text-xs bg-muted px-2 py-0.5 rounded truncate max-w-[200px] sm:max-w-md text-foreground">
                        {result.file.sha256}
                      </span>
                    </div>
                    <div className="text-xs text-muted-foreground font-mono">
                      {result.file.filename} · {formatBytes(result.file.size)} ·{" "}
                      {result.analysis.frames_analyzed} frame{result.analysis.frames_analyzed === 1 ? "" : "s"} analyzed
                    </div>
                  </div>

                  <div className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
                    <span className="flex items-center gap-1">
                      <CheckCircle className="h-3 w-3 text-green-500" /> Received
                    </span>
                    <span className="text-border">→</span>
                    <span className="flex items-center gap-1">
                      <CheckCircle className="h-3 w-3 text-green-500" /> Analyzed
                    </span>
                    <span className="text-border">→</span>
                    <span className="flex items-center gap-1">
                      <CheckCircle className="h-3 w-3 text-green-500" /> Fused
                    </span>
                  </div>
                </div>

                {previewUrl && (
                  <Card className="overflow-hidden">
                    <CardHeader className="pb-0">
                      <CardTitle className="font-mono text-xs tracking-widest text-muted-foreground uppercase">
                        Media Preview
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="p-6 flex justify-center">
                      <div className="relative rounded-xl overflow-hidden shadow-2xl ring-1 ring-border bg-black/80">
                        {/* Forensic viewfinder corner accents */}
                        <div className="pointer-events-none absolute inset-3 z-10">
                          {[
                            "top-0 left-0 border-t-2 border-l-2 rounded-tl-sm",
                            "top-0 right-0 border-t-2 border-r-2 rounded-tr-sm",
                            "bottom-0 left-0 border-b-2 border-l-2 rounded-bl-sm",
                            "bottom-0 right-0 border-b-2 border-r-2 rounded-br-sm",
                          ].map((cls) => (
                            <span
                              key={cls}
                              className={`absolute h-5 w-5 border-[#ea580c]/70 ${cls}`}
                            />
                          ))}
                        </div>
                        {previewKind === "image" ? (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={previewUrl}
                            alt="Uploaded media preview"
                            className="max-h-96 max-w-full object-contain"
                          />
                        ) : (
                          <MediaVideoPreview
                            src={previewUrl}
                            filename={previewFilename}
                          />
                        )}
                      </div>
                    </CardContent>
                  </Card>
                )}

                <div className="grid grid-cols-1 md:grid-cols-3 gap-6 items-start">
                  {/* Left Column: Forensic Assessment + File & Container Integrity */}
                  <div className="md:col-span-1 space-y-6">
                    {/* 1. Assessment Hero Card */}
                    <Card
                      className="relative overflow-hidden"
                      style={{
                        backgroundColor: `${meta.color}0d`,
                        borderColor: `${meta.color}33`,
                      }}
                    >
                      <div className="absolute -top-4 -right-4 p-4 opacity-10 pointer-events-none">
                        {isInconclusive ? (
                          <HelpCircle className="h-32 w-32" />
                        ) : isHighRisk ? (
                          <ShieldAlert className="h-32 w-32" />
                        ) : (
                          <ShieldCheck className="h-32 w-32" />
                        )}
                      </div>

                      <CardHeader className="pb-3">
                        <CardTitle className="flex items-center gap-2" style={{ color: meta.color }}>
                          {isInconclusive ? (
                            <HelpCircle className="h-5 w-5" />
                          ) : isHighRisk ? (
                            <ShieldAlert className="h-5 w-5" />
                          ) : (
                            <ShieldCheck className="h-5 w-5" />
                          )}
                          Forensic Assessment
                        </CardTitle>
                        <CardDescription>Calibrated Multi-Signal Decision</CardDescription>
                      </CardHeader>

                      <CardContent className="space-y-4">
                        <div className="flex items-baseline justify-between gap-2 border-b border-border/40 pb-3">
                          <div>
                            {isInconclusive ? (
                              <h2 className="text-3xl font-black tracking-tight" style={{ color: meta.color }}>
                                Inconclusive
                              </h2>
                            ) : (
                              <h2 className="text-5xl font-black tracking-tighter" style={{ color: meta.color }}>
                                {Math.round(result.scores.final)}%
                              </h2>
                            )}
                            <p className="font-mono text-xs font-bold uppercase tracking-wider mt-1" style={{ color: meta.color }}>
                              {result.risk.label}
                            </p>
                          </div>
                          <Badge variant={tierBadgeVariant(tier)} className="font-mono text-xs px-2.5 py-1">
                            {tier}
                          </Badge>
                        </div>

                        <p className="text-xs font-mono text-muted-foreground leading-relaxed">
                          {isInconclusive
                            ? result.risk.inconclusive_reason ?? "Not enough usable facial evidence was available."
                            : "Automated probabilistic assessment based on multi-domain forensic evidence."}
                        </p>

                        <div className="pt-3 px-2">
                          <a 
                            href={reportUrl(result.case_id)} 
                            target="_blank" 
                            rel="noopener noreferrer"
                            className="block w-full"
                          >
                            <Button className="w-full font-mono text-xs bg-[#ea580c] hover:bg-[#ea580c]/90 text-white font-bold py-3.5 px-6 h-auto rounded-lg shadow-sm flex items-center justify-center gap-3 transition-all">
                              <Download className="h-4 w-4 shrink-0" />
                              <span className="truncate">Download PDF Dossier (Form 2026-F)</span>
                            </Button>
                          </a>
                        </div>
                      </CardContent>
                    </Card>

                    {/* 2. File & Container Integrity Card */}
                    <Card className="border-border/60 bg-card/60 backdrop-blur-sm">
                      <CardHeader className="pb-3">
                        <CardTitle className="text-sm font-mono tracking-wider uppercase text-foreground flex items-center gap-2">
                          <FileText className="h-4 w-4 text-[#ea580c]" />
                          Container Integrity
                        </CardTitle>
                      </CardHeader>
                      <CardContent className="space-y-3 font-mono text-xs">
                        <div className="flex items-center justify-between pb-2 border-b border-border/40">
                          <span className="text-muted-foreground">Format:</span>
                          <span className="font-bold text-foreground uppercase">{result.file.mime_type.split("/")[1] || "MP4"}</span>
                        </div>
                        <div className="flex items-center justify-between pb-2 border-b border-border/40">
                          <span className="text-muted-foreground">File Size:</span>
                          <span className="font-bold text-foreground">{formatBytes(result.file.size)}</span>
                        </div>
                        <div className="flex items-center justify-between pb-2 border-b border-border/40">
                          <span className="text-muted-foreground">Frames Analyzed:</span>
                          <span className="font-bold text-foreground">{result.analysis.frames_analyzed} sampled</span>
                        </div>
                        <div className="flex items-center justify-between">
                          <span className="text-muted-foreground">Case Status:</span>
                          <span className="font-bold text-emerald-500 uppercase flex items-center gap-1">
                            <CheckCircle className="h-3 w-3" /> Complete
                          </span>
                        </div>
                        {result.exif.available && (
                          <div className="pt-2">
                            <Button 
                              variant="outline" 
                              className="w-full font-mono text-xs py-2.5 px-3 h-auto bg-background/50 hover:bg-muted rounded-lg flex items-center justify-center gap-2"
                              onClick={() => setExifOpen(true)}
                            >
                              <ScanSearch className="h-3.5 w-3.5 shrink-0" />
                              <span>Inspect Raw EXIF ({result.exif.field_count} fields)</span>
                            </Button>
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  </div>

                  <Card className="md:col-span-2">
                    <CardHeader className="pb-3">
                      <div className="flex items-center justify-between">
                        <div>
                          <CardTitle>Evidence Matrix</CardTitle>
                          <CardDescription>Multi-signal forensic breakdown and decision telemetry</CardDescription>
                        </div>
                        <Badge variant="outline" className="font-mono text-xs">
                          {result.evidence.length} Signals Evaluated
                        </Badge>
                      </div>
                    </CardHeader>
                    <CardContent>
                      <Table>
                        <TableHeader>
                          <TableRow>
                            <TableHead className="w-[170px]">Signal Layer</TableHead>
                            <TableHead className="w-[125px]">Score / Severity</TableHead>
                            <TableHead className="w-[185px] min-w-[180px]">Status</TableHead>
                            <TableHead>Forensic Finding</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {result.evidence.map((ev) => {
                            const displayName = SIGNAL_DISPLAY_NAME[ev.signal] ?? ev.signal
                            const isMultimodal = ev.signal === "Multimodal Analysis"
                            const isTemporal = ev.signal === "Temporal Analysis"
                            const isAuxiliaryCnn = ev.signal === "Lucent CNN" || ev.signal === "scratch_cnn"
                            const isPrimaryVisual = ev.signal === "Visual AI" || ev.signal === "visual"
                            
                            const roleTag = isPrimaryVisual
                              ? "Primary Calibrated"
                              : isAuxiliaryCnn
                                ? "Auxiliary Signal"
                                : ev.signal === "FFT"
                                  ? "Spectral Domain"
                                  : ev.signal === "Provenance"
                                    ? "Container Metadata"
                                    : isTemporal
                                      ? "Motion Consistency"
                                      : "Multimodal AI"

                            const status = isMultimodal
                              ? multimodalStatusLabel(ev.available, result.signal_details.multimodal?.overall_assessment ?? null)
                              : isTemporal
                                ? (result.signal_details.temporal?.level ?? "Inconclusive")
                                : evidenceStatus(ev.available, ev.low_confidence, ev.available ? ev.score : null)
                            const badgeVariant = isTemporal
                              ? (status === "HIGH ANOMALY" ? "destructive" : status === "MODERATE ANOMALY" ? "default" : "secondary")
                              : evidenceBadgeVariant(status)
                            return (
                              <TableRow key={ev.signal}>
                                <TableCell>
                                  <div className="font-semibold text-foreground text-sm">{displayName}</div>
                                  <div className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider mt-0.5">{roleTag}</div>
                                </TableCell>
                                <TableCell>
                                  {ev.score !== null && ev.available && !ev.low_confidence ? (
                                    <div className="space-y-1.5">
                                      <div className="text-xs font-mono font-bold">{Math.round(ev.score)}%</div>
                                      <div className="w-20 h-1.5 rounded-full bg-muted overflow-hidden">
                                        <div
                                          className={`h-full rounded-full ${
                                            ev.score >= 60 ? "bg-rose-500" : ev.score >= 35 ? "bg-amber-500" : "bg-emerald-500"
                                          }`}
                                          style={{ width: `${Math.min(100, Math.max(0, ev.score))}%` }}
                                        />
                                      </div>
                                    </div>
                                  ) : (
                                    <span className="text-xs font-mono text-muted-foreground">—</span>
                                  )}
                                </TableCell>
                                <TableCell className="whitespace-nowrap py-3">
                                  <Badge 
                                    variant={badgeVariant}
                                    className="px-3 py-1 text-[11px] font-mono whitespace-nowrap tracking-tight rounded-md inline-flex items-center justify-center font-medium shadow-none border border-border/40"
                                  >
                                    {status}
                                  </Badge>
                                </TableCell>
                                <TableCell className="text-xs text-muted-foreground leading-relaxed">{ev.finding}</TableCell>
                              </TableRow>
                            )
                          })}
                        </TableBody>
                      </Table>
                    </CardContent>
                  </Card>
                </div>

                {result.evidence_disagreement && (
                  <Card className="border-amber-500/30 bg-amber-500/5">
                    <CardContent className="flex items-start gap-3 py-4">
                      <AlertTriangle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
                      <div>
                        <p className="text-sm font-semibold text-foreground">Evidence disagreement detected</p>
                        <p className="text-sm text-muted-foreground mt-1">{result.evidence_disagreement}</p>
                      </div>
                    </CardContent>
                  </Card>
                )}

                <Card className="border-border/60 bg-card/40">
                  <CardHeader className="pb-3">
                    <CardTitle className="text-base flex items-center gap-2">
                      <Info className="h-4 w-4 text-cyan-500" />
                      How These Results Show Up & Forensic Decision Architecture
                    </CardTitle>
                    <CardDescription>
                      Transparent multi-layer forensic methodology and calibration breakdown
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4 text-xs text-muted-foreground leading-relaxed">
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                      <div className="p-3 rounded-md bg-muted/40 border border-border/40 space-y-1.5">
                        <div className="font-semibold text-foreground flex items-center gap-1.5">
                          <Activity className="h-3.5 w-3.5 text-blue-500" /> Primary Calibrated Core
                        </div>
                        <p>
                          Quantitative risk scores are computed via logistic regression calibrated on held-out validation benchmarks:
                          <span className="font-mono text-[11px] block text-foreground mt-1">
                            • Visual AI (Xception): 99.8% weight<br/>
                            • Frequency (FFT): 0.2% weight<br/>
                            • Provenance: 0.0% weight
                          </span>
                        </p>
                      </div>
                      <div className="p-3 rounded-md bg-muted/40 border border-border/40 space-y-1.5">
                        <div className="font-semibold text-foreground flex items-center gap-1.5">
                          <Fingerprint className="h-3.5 w-3.5 text-purple-500" /> Auxiliary Neural Forensics
                        </div>
                        <p>
                          Our scratch-trained <strong className="text-foreground">LucentCNN</strong> (4.89M params, Epoch 11) runs as an independent diagnostic check on 224x224 facial crops. It is surfaced separately to catch edge cases without distorting primary fusion accuracy.
                        </p>
                      </div>
                      <div className="p-3 rounded-md bg-muted/40 border border-border/40 space-y-1.5">
                        <div className="font-semibold text-foreground flex items-center gap-1.5">
                          <FileText className="h-3.5 w-3.5 text-amber-500" /> Container Provenance
                        </div>
                        <p>
                          Examines container bitstream tags, resolution profiles, frame rates, codec integrity, and EXIF sensor markers. Limited metadata is recorded as neutral rather than proof of manipulation.
                        </p>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <div className="flex justify-end pt-4 gap-4">
                  <Button variant="outline" className="font-mono" onClick={reset}>
                    <RotateCcw className="h-4 w-4 mr-2" /> Analyze Another
                  </Button>
                  {result.exif.available && (
                    <Button variant="outline" className="font-mono" onClick={() => setExifOpen(true)}>
                      <ScanSearch className="h-4 w-4 mr-2" /> EXIF Data
                    </Button>
                  )}
                  <a href={reportUrl(result.case_id)} target="_blank" rel="noopener noreferrer">
                    <Button className="font-mono bg-[#ea580c] hover:bg-[#ea580c]/90 text-white">
                      <Download className="h-4 w-4 mr-2" /> Download PDF Report
                    </Button>
                  </a>
                </div>
              </div>
            )}
          </motion.div>

          {result && (
            <Dialog open={exifOpen} onOpenChange={setExifOpen}>
              <DialogContent className="max-w-2xl max-h-[85vh] overflow-y-auto font-mono">
                <DialogHeader className="space-y-3">
                  <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3 pb-2 border-b border-border/40">
                    <div>
                      <DialogTitle className="flex items-center gap-2">
                        <ScanSearch className="h-5 w-5 text-cyan-400" /> EXIF / Technical Metadata
                      </DialogTitle>
                      <DialogDescription className="mt-1">
                        Raw metadata extracted directly from the original file via ExifTool
                        {result.exif.exiftool_version ? ` v${result.exif.exiftool_version}` : ""} —{" "}
                        {result.exif.field_count} field{result.exif.field_count === 1 ? "" : "s"} across{" "}
                        {Object.keys(result.exif.groups).length} group{Object.keys(result.exif.groups).length === 1 ? "" : "s"}.
                      </DialogDescription>
                    </div>
                    {result.exif.available && (
                      <div className="flex items-center gap-2 shrink-0 pt-1 sm:pt-0">
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          className="h-8 px-3 text-xs font-mono gap-1.5 border-border/60 hover:bg-muted"
                          onClick={copyExifToClipboard}
                        >
                          {copiedExif ? (
                            <>
                              <Check className="h-3.5 w-3.5 text-emerald-400" />
                              <span className="text-emerald-400 font-medium">Copied!</span>
                            </>
                          ) : (
                            <>
                              <Copy className="h-3.5 w-3.5" />
                              <span>Copy to Clipboard</span>
                            </>
                          )}
                        </Button>
                        <a
                          href={exifReportUrl(result.case_id)}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          <Button
                            size="sm"
                            className="h-8 px-3 text-xs font-mono gap-1.5 bg-[#ea580c] hover:bg-[#ea580c]/90 text-white font-medium"
                          >
                            <Download className="h-3.5 w-3.5" />
                            <span>Download EXIF PDF</span>
                          </Button>
                        </a>
                      </div>
                    )}
                  </div>
                </DialogHeader>
                {result.exif.available ? (
                  <>
                    <div className="mb-4">
                      <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-2">
                        Key Information
                      </p>
                      <div className="rounded-md border border-border overflow-hidden">
                        {Object.entries(result.exif.key_info).map(([key, value], i) => (
                          <div
                            key={key}
                            className={`grid grid-cols-[minmax(100px,35%)_1fr] gap-2 px-3 py-1.5 text-xs ${
                              i % 2 === 0 ? "bg-muted/30" : ""
                            }`}
                          >
                            <span className="text-muted-foreground truncate">{key}</span>
                            <span className="text-foreground break-all">{String(value)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                    <Accordion type="multiple" defaultValue={Object.keys(result.exif.groups).slice(0, 2)} className="w-full">
                    {Object.entries(result.exif.groups).map(([group, fields]) => (
                      <AccordionItem key={group} value={group}>
                        <AccordionTrigger className="text-sm font-semibold uppercase tracking-wide">
                          {group} <span className="text-muted-foreground font-normal ml-2">({Object.keys(fields).length})</span>
                        </AccordionTrigger>
                        <AccordionContent>
                          <div className="rounded-md border border-border overflow-hidden">
                            {Object.entries(fields).map(([key, value], i) => (
                              <div
                                key={key}
                                className={`grid grid-cols-[minmax(120px,40%)_1fr] gap-2 px-3 py-1.5 text-xs ${
                                  i % 2 === 0 ? "bg-muted/30" : ""
                                }`}
                              >
                                <span className="text-muted-foreground truncate">{key}</span>
                                <span className="text-foreground break-all">
                                  {Array.isArray(value) ? value.join(", ") : String(value)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </AccordionContent>
                      </AccordionItem>
                    ))}
                    </Accordion>
                  </>
                ) : (
                  <p className="text-sm text-muted-foreground">{result.exif.error ?? "No metadata available."}</p>
                )}
              </DialogContent>
            </Dialog>
          )}
        </div>
      </main>
      <Footer />
    </div>
  )
}
