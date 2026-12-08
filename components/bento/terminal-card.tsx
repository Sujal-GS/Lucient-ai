"use client"

export function TerminalCard() {
  const fileInfo = [
    "File Name: SAMPLE_VIDEO_001.mp4",
    "File Size: 24.7 MB",
    "Duration: 00:00:45",
    "Resolution: 1920x1080",
    "Hash: a3f6e8b9...7c2d4e1f"
  ]

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-2 border-b-2 border-foreground px-4 py-2">
        <span className="h-2 w-2 bg-[#ea580c]" />
        <span className="h-2 w-2 bg-foreground" />
        <span className="h-2 w-2 border border-foreground" />
        <span className="ml-auto text-[10px] tracking-widest text-muted-foreground uppercase">
          file_description.sys
        </span>
      </div>
      <div className="flex-1 bg-foreground p-4 overflow-hidden">
        <div className="flex flex-col gap-2">
          {fileInfo.map((line, i) => (
            <span
              key={i}
              className="text-xs text-background font-mono block"
            >
              {line}
            </span>
          ))}
          <span className="text-xs text-[#ea580c] font-mono animate-blink mt-2">{"_"}</span>
        </div>
      </div>
    </div>
  )
}
