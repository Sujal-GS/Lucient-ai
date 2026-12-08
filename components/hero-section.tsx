"use client"

import { WorkflowDiagram } from "@/components/workflow-diagram"
import { ArrowRight, ChevronDown } from "lucide-react"
import { motion } from "framer-motion"
import { AsciiRipple } from "@/components/ui/ascii-ripple"

import { useRouter } from "next/navigation"

const ease = [0.22, 1, 0.36, 1] as const

export function HeroSection() {
  const router = useRouter()

  const scrollToMatrix = () => {
    const el = document.getElementById("forensics-matrix")
    if (el) {
      el.scrollIntoView({ behavior: "smooth" })
    }
  }

  return (
    <section className="relative w-full px-8 pt-12 pb-16 lg:px-16 min-h-[calc(100vh-80px)] flex flex-col justify-center items-center overflow-hidden">
      <AsciiRipple />
      <div className="relative z-10 flex flex-col items-center text-center w-full">
        {/* Top headline: VERIFY. PROVE. */}
        <motion.h1
          initial={{ opacity: 0, y: 30, filter: "blur(8px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          transition={{ duration: 0.7, ease }}
          className="font-pixel text-5xl sm:text-7xl lg:text-8xl xl:text-[9rem] tracking-tight text-foreground mb-4 select-none"
        >
          VERIFY. PROVE.
        </motion.h1>

        {/* Central Workflow Diagram */}
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.6, delay: 0.15, ease }}
          className="w-full max-w-4xl my-6 lg:my-10"
        >
          <WorkflowDiagram />
        </motion.div>

        {/* Bottom headline: FORENSICS. */}
        <motion.h1
          initial={{ opacity: 0, y: 30, filter: "blur(8px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          transition={{ duration: 0.7, delay: 0.25, ease }}
          className="font-pixel text-5xl sm:text-7xl lg:text-8xl xl:text-[9rem] tracking-tight text-foreground mb-6 select-none"
          aria-hidden="true"
        >
          FORENSICS.
        </motion.h1>

        {/* Sub-headline */}
        <motion.p
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.45, ease }}
          className="text-sm lg:text-base text-muted-foreground max-w-2xl mb-8 leading-relaxed font-mono"
        >
          LUCENT cross-examines independent forensic signals to determine whether AI-generated media is real or synthetic — delivering evidence, confidence scores, and a structured audit report.
        </motion.p>

        {/* CTA Button */}
        <motion.button
          onClick={() => router.push('/analyze')}
          initial="initial"
          animate="animate"
          whileHover="hover"
          whileTap="tap"
          variants={{
            initial: { opacity: 0, y: 10 },
            animate: { opacity: 1, y: 0, transition: { duration: 0.5, delay: 0.6, ease } },
            hover: { scale: 1.02 },
            tap: { scale: 0.98 }
          }}
          className="group relative flex items-center gap-0 bg-foreground text-background text-base font-mono tracking-wider uppercase mt-2 overflow-hidden shadow-lg"
        >
          <motion.div 
            className="absolute inset-0 bg-[#ea580c] origin-left"
            variants={{
              initial: { scaleX: 0 },
              animate: { scaleX: 0 },
              hover: { scaleX: 1, transition: { ease: [0.22, 1, 0.36, 1], duration: 0.4 } },
              tap: { scaleX: 1 }
            }}
          />
          <span className="relative flex items-center justify-center w-12 h-12 bg-[#ea580c] z-10 border-r border-background/20">
            <motion.span
              className="inline-flex"
              variants={{
                initial: { x: 0 },
                animate: { x: 0 },
                hover: { x: 5 },
                tap: { x: 5 }
              }}
              transition={{ type: "spring", stiffness: 400, damping: 20 }}
            >
              <ArrowRight size={20} strokeWidth={2} className="text-background" />
            </motion.span>
          </span>
          <span className="relative px-6 py-3 z-10 group-hover:text-background transition-colors font-bold tracking-widest">
            ANALYZE MEDIA
          </span>
        </motion.button>

        {/* Dynamic Scroll Transition Cue */}
        <motion.div
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.75, ease }}
          onClick={scrollToMatrix}
          className="mt-12 flex flex-col items-center gap-2.5 cursor-pointer group select-none"
        >
          <div className="flex items-center gap-2 px-3.5 py-1 rounded-full border border-border/70 bg-card/60 backdrop-blur-md text-[11px] font-mono text-muted-foreground group-hover:text-foreground group-hover:border-[#ea580c]/60 group-hover:bg-card/90 transition-all duration-300 shadow-sm">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#ea580c] opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-[#ea580c]" />
            </span>
            <span className="tracking-widest uppercase text-[10px]">SCROLL TO EXPLORE ENGINE</span>
            <ChevronDown className="w-3.5 h-3.5 text-[#ea580c] group-hover:translate-y-0.5 transition-transform duration-200" />
          </div>

          {/* Animated Cyber-Forensic Scroll Mouse Pill */}
          <div className="relative w-5 h-8 rounded-full border border-muted-foreground/30 group-hover:border-[#ea580c]/80 flex justify-center p-1 transition-colors duration-300 bg-background/50 backdrop-blur-sm">
            <motion.div
              animate={{
                y: [0, 12, 0],
                opacity: [1, 0.3, 1],
              }}
              transition={{
                duration: 1.8,
                repeat: Infinity,
                ease: "easeInOut",
              }}
              className="w-1 h-2 rounded-full bg-[#ea580c] shadow-[0_0_8px_#ea580c]"
            />
          </div>
        </motion.div>
      </div>
    </section>
  )
}
