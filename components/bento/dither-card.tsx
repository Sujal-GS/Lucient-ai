"use client"

import { Play, SkipBack, SkipForward, Maximize, Volume2 } from "lucide-react"

export function DitherCard() {
  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between border-b-2 border-foreground px-4 py-2">
        <span className="text-[10px] tracking-widest text-muted-foreground uppercase">
          media_preview.sys
        </span>
        <span className="text-[10px] tracking-widest text-muted-foreground">1920x1080</span>
      </div>
      <div className="flex-1 flex flex-col p-4 bg-background">
        <div className="flex-1 border-2 border-dashed border-muted-foreground flex flex-col items-center justify-center text-center p-6 bg-muted/20 relative">
          <span className="text-sm font-mono text-muted-foreground">
            [🖼️ IMAGE / VIDEO PREVIEW PLACEHOLDER]
          </span>
          
          {/* Mock Playback Controls */}
          <div className="absolute bottom-0 left-0 right-0 p-3 bg-foreground/5 border-t border-foreground/10 flex items-center justify-between">
            <div className="flex items-center gap-3 text-foreground">
              <SkipBack size={14} />
              <Play size={16} className="text-[#ea580c] fill-[#ea580c]" />
              <SkipForward size={14} />
              <span className="text-[10px] font-mono ml-2">00:00:12 / 00:00:45</span>
            </div>
            <div className="flex items-center gap-3 text-foreground">
              <Volume2 size={14} />
              <Maximize size={14} />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
