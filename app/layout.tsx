import type { Metadata, Viewport } from 'next'
import { JetBrains_Mono } from 'next/font/google'
import { GeistPixelGrid } from 'geist/font/pixel'
import { ThemeProvider } from '@/components/theme-provider'

import './globals.css'

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  variable: '--font-mono',
})

export const metadata: Metadata = {
  title: 'Lucent.AI | Multi-Layer Deepfake & Media Forensics Platform',
  description:
    'Enterprise cyber-forensic video and image deepfake detection powered by calibrated visual AI, frequency analysis, custom convolutional forensics, container provenance, and temporal flow diagnostics.',
  keywords: [
    'deepfake detection',
    'media forensics',
    'AI video forensics',
    'synthetic media detection',
    'cyber forensics',
    'FaceForensics',
    'Xception deepfake',
    'LucentCNN',
    'FFT frequency analysis',
    'EXIF metadata analysis',
    'video manipulation detection',
    'trust and safety AI',
    'forensic verification',
  ],
  authors: [{ name: 'Lucent.AI' }],
  creator: 'Lucent.AI',
  publisher: 'Lucent.AI Forensics',
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      'max-video-preview': -1,
      'max-image-preview': 'large',
      'max-snippet': -1,
    },
  },
  openGraph: {
    type: 'website',
    locale: 'en_US',
    title: 'Lucent.AI | Multi-Layer Deepfake & Media Forensics Platform',
    description:
      'Enterprise cyber-forensic video and image deepfake detection powered by calibrated visual AI, frequency analysis, custom convolutional forensics, container provenance, and temporal flow diagnostics.',
    siteName: 'Lucent.AI',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Lucent.AI | Multi-Layer Deepfake & Media Forensics Platform',
    description:
      'Enterprise cyber-forensic video and image deepfake detection powered by calibrated visual AI, frequency analysis, custom convolutional forensics, container provenance, and temporal flow diagnostics.',
    creator: '@lucentai',
  },
  icons: {
    icon: [
      { url: '/icon.svg', type: 'image/svg+xml' },
    ],
    shortcut: '/icon.svg',
    apple: '/icon.svg',
  },
  category: 'technology',
}

export const viewport: Viewport = {
  themeColor: '#F2F1EA',
  width: 'device-width',
  initialScale: 1,
  maximumScale: 5,
}

import { LoadingScreen } from '@/components/loading-screen'

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en" className={`${jetbrainsMono.variable} ${GeistPixelGrid.variable}`} suppressHydrationWarning>
      <body className="font-mono antialiased">
        <ThemeProvider attribute="class" defaultTheme="light" enableSystem={false} disableTransitionOnChange>
          <LoadingScreen />
          {children}
        </ThemeProvider>
      </body>
    </html>
  )
}
