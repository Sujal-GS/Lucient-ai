"use client"

import { motion } from "framer-motion"
import { useEffect, useState } from "react"
import Link from "next/link"

const LEFT_LABELS = ["VISUAL MODEL", "LUCENT CNN", "FFT ANALYSIS"]
const RIGHT_LABELS = ["PROVENANCE", "META-JUDGE", "AUDIT REPORT"]

function PillLabel({
  label,
  x,
  y,
  delay,
}: {
  label: string
  x: number
  y: number
  delay: number
}) {
  return (
    <motion.g
      initial={{ opacity: 0, x: x > 400 ? 20 : -20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.5, delay }}
    >
      <rect
        x={x}
        y={y}
        width={110}
        height={26}
        rx={13}
        fill="none"
        stroke="hsl(var(--foreground))"
        strokeWidth={1.5}
      />
      <text
        x={x + 55}
        y={y + 17}
        textAnchor="middle"
        fill="hsl(var(--foreground))"
        fontSize={10}
        fontFamily="var(--font-mono), monospace"
        fontWeight={500}
        letterSpacing="0.05em"
      >
        {label}
      </text>
    </motion.g>
  )
}

export function WorkflowDiagram() {
  const [mounted, setMounted] = useState(false)

  useEffect(() => {
    setMounted(true)
  }, [])

  if (!mounted) {
    return <div className="h-[200px] w-full" />
  }

  const centerX = 400
  const centerY = 100

  return (
    <div className="relative w-full max-w-[800px] mx-auto">
      <svg
        viewBox="0 0 800 200"
        className="w-full h-auto"
        role="img"
        aria-label="Workflow diagram showing connected deployment stages: Train, Package, Version, Route, Deploy, Observe"
      >
        {/* Left lines from center to left labels (Orthogonal / PCB Style) */}
        {LEFT_LABELS.map((_, i) => {
          const pillX = 60
          const pillY = 30 + i * 60
          const startX = centerX - 40
          const startY = centerY
          const endX = pillX + 110
          const endY = pillY + 13
          const midX = (startX + endX) / 2

          const pathD = `M ${startX} ${startY} L ${midX} ${startY} L ${midX} ${endY} L ${endX} ${endY}`

          return (
            <motion.path
              key={`left-line-${i}`}
              d={pathD}
              fill="none"
              stroke="hsl(var(--border))"
              strokeWidth={1.5}
              strokeLinejoin="round"
              initial={{ pathLength: 0, opacity: 0 }}
              animate={{ pathLength: 1, opacity: 1 }}
              transition={{ duration: 0.8, delay: 0.2 + i * 0.1 }}
            />
          )
        })}

        {/* Right lines from center to right labels (Orthogonal / PCB Style) */}
        {RIGHT_LABELS.map((_, i) => {
          const pillX = 630
          const pillY = 30 + i * 60
          const startX = centerX + 40
          const startY = centerY
          const endX = pillX
          const endY = pillY + 13
          const midX = (startX + endX) / 2

          const pathD = `M ${startX} ${startY} L ${midX} ${startY} L ${midX} ${endY} L ${endX} ${endY}`

          return (
            <motion.path
              key={`right-line-${i}`}
              d={pathD}
              fill="none"
              stroke="hsl(var(--border))"
              strokeWidth={1.5}
              strokeLinejoin="round"
              initial={{ pathLength: 0, opacity: 0 }}
              animate={{ pathLength: 1, opacity: 1 }}
              transition={{ duration: 0.8, delay: 0.2 + i * 0.1 }}
            />
          )
        })}

        {/* Hardware-accelerated GPU data packets flowing along lines */}
        {LEFT_LABELS.map((_, i) => {
          const pillX = 60
          const pillY = 30 + i * 60
          const startX = centerX - 40
          const startY = centerY
          const endX = pillX + 110
          const endY = pillY + 13
          const midX = (startX + endX) / 2
          const pathD = `M ${endX},${endY} L ${midX},${endY} L ${midX},${startY} L ${startX},${startY}`
          const delay = 0.5 + i * 0.45

          return (
            <g key={`left-packet-${i}`}>
              <circle r={3.5} fill="#ea580c">
                <animateMotion
                  path={pathD}
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                  keyPoints="0;0.38;0.62;1"
                  keyTimes="0;0.35;0.65;1"
                />
                <animate
                  attributeName="opacity"
                  values="0;1;1;0"
                  keyTimes="0;0.08;0.92;1"
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                />
              </circle>
              {/* Soft orange glow shadow */}
              <circle r={7} fill="#ea580c" opacity={0.3}>
                <animateMotion
                  path={pathD}
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                  keyPoints="0;0.38;0.62;1"
                  keyTimes="0;0.35;0.65;1"
                />
                <animate
                  attributeName="opacity"
                  values="0;0.35;0.35;0"
                  keyTimes="0;0.08;0.92;1"
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                />
              </circle>
            </g>
          )
        })}

        {RIGHT_LABELS.map((_, i) => {
          const pillX = 630
          const pillY = 30 + i * 60
          const startX = centerX + 40
          const startY = centerY
          const endX = pillX
          const endY = pillY + 13
          const midX = (startX + endX) / 2
          const pathD = `M ${startX},${startY} L ${midX},${startY} L ${midX},${endY} L ${endX},${endY}`
          const delay = 0.8 + i * 0.45

          return (
            <g key={`right-packet-${i}`}>
              <circle r={3.5} fill="#ea580c">
                <animateMotion
                  path={pathD}
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                  keyPoints="0;0.38;0.62;1"
                  keyTimes="0;0.35;0.65;1"
                />
                <animate
                  attributeName="opacity"
                  values="0;1;1;0"
                  keyTimes="0;0.08;0.92;1"
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                />
              </circle>
              {/* Soft orange glow shadow */}
              <circle r={7} fill="#ea580c" opacity={0.3}>
                <animateMotion
                  path={pathD}
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                  keyPoints="0;0.38;0.62;1"
                  keyTimes="0;0.35;0.65;1"
                />
                <animate
                  attributeName="opacity"
                  values="0;0.35;0.35;0"
                  keyTimes="0;0.08;0.92;1"
                  dur="2.4s"
                  begin={`${delay}s`}
                  repeatCount="indefinite"
                />
              </circle>
            </g>
          )
        })}

        {/* Left pill labels */}
        {LEFT_LABELS.map((label, i) => (
          <PillLabel
            key={`left-${label}`}
            label={label}
            x={60}
            y={30 + i * 60}
            delay={0.1 + i * 0.1}
          />
        ))}

        {/* Right pill labels */}
        {RIGHT_LABELS.map((label, i) => (
          <PillLabel
            key={`right-${label}`}
            label={label}
            x={630}
            y={30 + i * 60}
            delay={0.1 + i * 0.1}
          />
        ))}

        {/* Center logo square - CLICKABLE to /analyze */}
        <Link href="/analyze" className="cursor-pointer group">
          <motion.g
            initial={{ opacity: 0, scale: 0.5 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.4, delay: 0.1 }}
            whileHover={{ scale: 1.1 }}
            whileTap={{ scale: 0.9 }}
          >
            <rect
              x={centerX - 36}
              y={centerY - 36}
              width={72}
              height={72}
              fill="hsl(var(--muted))"
              stroke="hsl(var(--border))"
              strokeWidth={1.5}
              className="group-hover:stroke-[#ea580c] transition-colors duration-300"
            />
            {/* Lucent Prism / Core Shape */}
            <polygon 
              points={`${centerX},${centerY-18} ${centerX+18},${centerY} ${centerX},${centerY+18} ${centerX-18},${centerY}`}
              fill="none" 
              stroke="hsl(var(--foreground))" 
              strokeWidth={2}
              strokeLinejoin="round"
            />
            <polygon 
              points={`${centerX},${centerY-18} ${centerX+8},${centerY} ${centerX},${centerY+18} ${centerX-8},${centerY}`}
              fill="none" 
              stroke="#ea580c" 
              strokeWidth={1.5}
              strokeLinejoin="round"
            />
            <circle cx={centerX} cy={centerY} r={3} fill="#ea580c" />
            {/* Pulsing ring */}
            <circle cx={centerX} cy={centerY} r={30} fill="none" stroke="#ea580c" strokeWidth={1}>
              <animate
                attributeName="r"
                values="30;34;30"
                dur="3s"
                repeatCount="indefinite"
              />
              <animate
                attributeName="opacity"
                values="0.6;0.2;0.6"
                dur="3s"
                repeatCount="indefinite"
              />
            </circle>
            
            {/* Call to action text */}
            <text
              x={centerX}
              y={centerY + 55}
              textAnchor="middle"
              fill="#ea580c"
              fontSize={11}
              fontFamily="var(--font-mono), monospace"
              fontWeight={600}
              letterSpacing="0.05em"
              className="opacity-80 group-hover:opacity-100 transition-opacity duration-300"
            >
              LUCENT CORE
            </text>
          </motion.g>
        </Link>
      </svg>
    </div>
  )
}
