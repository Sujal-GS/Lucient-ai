"use client"

import { useEffect, useState } from "react"
import { AlertCircle, AlertTriangle, CheckCircle2 } from "lucide-react"

const SIGNALS = [
  { name: "Acoustic Trace", result: "rPPG Phase Anomaly Detected", status: "DANGER" },
  { name: "Provenance", result: "C2PA Signature Missing", status: "WARNING" },
  { name: "Synthetic DNA", result: "DIRE Reconstruction Match", status: "DANGER" },
]

export function StatusCard() {
  const [tick, setTick] = useState(0)

  useEffect(() => {
    const interval = setInterval(() => {
      setTick((t) => t + 1)
    }, 2000)
    return () => clearInterval(interval)
  }, [])

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between border-b-2 border-foreground px-4 py-2">
        <span className="text-[10px] tracking-widest text-muted-foreground uppercase">
          forensic_signals.log
        </span>
        <span className="text-[10px] tracking-widest text-muted-foreground">
          {`TICK:${String(tick).padStart(4, "0")}`}
        </span>
      </div>
      <div className="flex-1 flex flex-col p-4 gap-0 justify-center">
        {SIGNALS.map((signal) => (
          <div
            key={signal.name}
            className="flex flex-col gap-1 py-4 border-b border-border last:border-none"
          >
            <span className="text-[10px] tracking-[0.15em] uppercase text-muted-foreground">
              {signal.name}
            </span>
            <div className="flex items-center gap-2">
              {signal.status === "DANGER" ? (
                <AlertCircle size={14} className="text-[#ea580c]" />
              ) : (
                <AlertTriangle size={14} className="text-yellow-500" />
              )}
              <span className="text-xs font-mono text-foreground">{signal.result}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
