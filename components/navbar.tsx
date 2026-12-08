"use client"

import { useState } from "react"
import { motion, AnimatePresence, useScroll, useMotionValueEvent } from "framer-motion"
import { ThemeToggle } from "@/components/theme-toggle"
import { RandomLetterSwap } from "@/components/ui/random-letter-swap"
import Link from "next/link"
import { usePathname, useRouter } from "next/navigation"
import { Menu, X } from "lucide-react"

const NAV_ITEMS = [
  { label: "ENTERPRISE", href: "/enterprise" },
  { label: "INTELLIGENCE", href: "/intelligence" },
  { label: "ABOUT", href: "/about" },
]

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

export function Navbar() {
  const router = useRouter()
  const pathname = usePathname()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [hidden, setHidden] = useState(false)

  const { scrollY } = useScroll()

  useMotionValueEvent(scrollY, "change", (latest) => {
    const previous = scrollY.getPrevious() ?? 0
    if (latest > previous && latest > 100) {
      setHidden(true)
    } else {
      setHidden(false)
    }
  })

  return (
    <motion.header
      variants={{
        visible: { y: 0, opacity: 1 },
        hidden: { y: "-120%", opacity: 0 },
      }}
      animate={hidden ? "hidden" : "visible"}
      transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
      className="sticky top-0 left-0 right-0 w-full px-4 pt-4 lg:px-6 lg:pt-6 z-50 pointer-events-auto"
    >
      <nav className="w-full border border-foreground/20 rounded-xl bg-background/80 backdrop-blur-md px-6 py-3 lg:px-8 shadow-lg shadow-black/5">
        <div className="flex items-center justify-between">
          {/* Logo */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.2, duration: 0.4 }}
          >
            <Link href="/" className="flex items-center gap-3 group">
              <LucentLogo className="text-foreground group-hover:text-[#ea580c] transition-colors" />
              <span className="text-xs font-mono tracking-[0.15em] uppercase font-bold group-hover:text-[#ea580c] transition-colors">
                LUCENT.AI
              </span>
            </Link>
          </motion.div>

          {/* Center nav links (Desktop) */}
          <div className="hidden md:flex items-center gap-8">
            {NAV_ITEMS.map((item, i) => {
              const isActive = pathname === item.href
              return (
                <Link
                  key={item.label}
                  href={item.href}
                  className="relative group py-1"
                >
                  <motion.div
                    initial={{ opacity: 0, y: -8 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.3 + i * 0.06, duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
                    className={`text-xs font-mono tracking-widest uppercase transition-colors duration-200 ${
                      isActive ? "text-foreground font-bold" : "text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    <RandomLetterSwap
                      label={item.label}
                      staggerDuration={0.025}
                      transition={{ duration: 0.6, type: "spring" }}
                    />
                  </motion.div>
                  {isActive && (
                    <motion.div
                      layoutId="navbar-active-indicator"
                      className="absolute -bottom-1 left-0 right-0 h-0.5 bg-[#ea580c] rounded-full"
                      transition={{ type: "spring", stiffness: 350, damping: 30 }}
                    />
                  )}
                </Link>
              )
            })}
          </div>

          {/* Right side: Login + CTA + Mobile Toggle */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.5, duration: 0.4 }}
            className="flex items-center gap-3"
          >
            <ThemeToggle />
            <motion.button
              onClick={() => router.push('/analyze')}
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
              className="hidden sm:block bg-foreground text-background px-4 py-2 rounded-md text-xs font-mono tracking-widest uppercase font-semibold hover:bg-foreground/90 transition-colors"
            >
              START ANALYSIS
            </motion.button>
            
            {/* Mobile Menu Button */}
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="md:hidden p-2 text-foreground/80 hover:text-foreground focus:outline-none"
              aria-label="Toggle Navigation Menu"
            >
              {mobileMenuOpen ? <X size={20} /> : <Menu size={20} />}
            </button>
          </motion.div>
        </div>

        {/* Mobile Dropdown Menu */}
        <AnimatePresence>
          {mobileMenuOpen && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
              className="md:hidden pt-4 pb-2 border-t border-border mt-3 flex flex-col gap-3"
            >
              {NAV_ITEMS.map((item) => {
                const isActive = pathname === item.href
                return (
                  <Link
                    key={item.label}
                    href={item.href}
                    onClick={() => setMobileMenuOpen(false)}
                    className={`flex items-center justify-between py-2 text-xs font-mono tracking-widest uppercase rounded-lg px-3 transition-colors ${
                      isActive
                        ? "bg-[#ea580c]/10 text-[#ea580c] font-bold"
                        : "text-muted-foreground hover:bg-muted/50 hover:text-foreground"
                    }`}
                  >
                    <span>{item.label}</span>
                    {isActive && <span className="h-1.5 w-1.5 rounded-full bg-[#ea580c]" />}
                  </Link>
                )
              })}
              <div className="pt-2">
                <button
                  onClick={() => {
                    setMobileMenuOpen(false)
                    router.push('/analyze')
                  }}
                  className="w-full bg-[#ea580c] text-white py-2.5 rounded-md text-xs font-mono tracking-widest uppercase font-bold"
                >
                  START ANALYSIS
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </nav>
    </motion.header>
  )
}
