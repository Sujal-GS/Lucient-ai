import { Navbar } from "@/components/navbar"
import { HeroSection } from "@/components/hero-section"
import { ForensicsBento } from "@/components/forensics-bento"
import { ForensicsComparisonSlider } from "@/components/forensics-comparison-slider"
import { PipelineFlow } from "@/components/pipeline-flow"
import { Footer } from "@/components/footer"

export default function Page() {
  return (
    <div className="min-h-screen dot-grid-bg flex flex-col">
      <Navbar />
      <main className="flex-1 flex flex-col">
        <HeroSection />
        <ForensicsBento />
        <ForensicsComparisonSlider />
        <PipelineFlow />
      </main>
      <Footer />
    </div>
  )
}
