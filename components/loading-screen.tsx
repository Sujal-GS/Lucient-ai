"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+";

function ScrambleLoadText({ target, onComplete }: { target: string, onComplete: () => void }) {
  // Initialize with target to prevent SSR hydration mismatch
  const [display, setDisplay] = useState(target);

  useEffect(() => {
    // Immediately scramble on mount
    setDisplay(target.split('').map(() => CHARS[Math.floor(Math.random() * CHARS.length)]).join(''));
    
    let iterations = 0;
    const maxIterations = 20;
    
    const interval = setInterval(() => {
      if (iterations >= maxIterations) {
        setDisplay(target);
        clearInterval(interval);
        setTimeout(onComplete, 1200); // Wait 1.2s before calling onComplete to let user read it
        return;
      }
      
      setDisplay(prev => prev.split('').map((char, i) => {
        // Gradually reveal actual characters
        if (i < iterations / (maxIterations / target.length)) {
          return target[i];
        }
        return CHARS[Math.floor(Math.random() * CHARS.length)];
      }).join(''));
      
      iterations++;
    }, 50);
    
    return () => clearInterval(interval);
  }, [target, onComplete]);

  return (
    <span className="font-pixel text-4xl sm:text-6xl tracking-widest text-[#ea580c] select-none">
      {display}
    </span>
  );
}

export function LoadingScreen() {
  const [show, setShow] = useState(true);

  useEffect(() => {
    const hasLoaded = sessionStorage.getItem("lucent_loaded");
    if (hasLoaded) {
      setShow(false);
    }
  }, []);

  const handleComplete = () => {
    sessionStorage.setItem("lucent_loaded", "true");
    setShow(false);
  };

  return (
    <AnimatePresence>
      {show && (
        <motion.div
          initial={{ opacity: 1 }}
          exit={{ opacity: 0, filter: "blur(10px)", scale: 1.05 }}
          transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-background dot-grid-bg"
        >
          <div className="flex flex-col items-center gap-6">
            <ScrambleLoadText 
              target="LUCENT CORE"
              onComplete={handleComplete}
            />
            <motion.div 
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.2 }}
              className="text-[10px] tracking-[0.3em] font-mono text-muted-foreground uppercase flex flex-col items-center gap-2"
            >
              <span className="inline-block h-4 w-4 border-2 border-muted-foreground border-t-[#ea580c] rounded-full animate-spin" />
              Initializing Forensic Engine...
            </motion.div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
