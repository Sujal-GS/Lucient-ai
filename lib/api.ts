import type { AnalysisResult } from "./types"

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000"
const API = `${BACKEND_URL}/api`

export class ApiRequestError extends Error {
  status?: number
  constructor(message: string, status?: number) {
    super(message)
    this.name = "ApiRequestError"
    this.status = status
  }
}

async function extractErrorDetail(res: Response): Promise<string> {
  try {
    const body = await res.json()
    if (typeof body?.detail === "string") return body.detail
  } catch {
    // response wasn't JSON (e.g. a raw 502 from a proxy) -- fall through
  }
  return `Request failed (${res.status})`
}

export async function analyzeMedia(
  file: File,
  onUploadProgress?: (percent: number) => void,
): Promise<AnalysisResult> {
  const form = new FormData()
  form.append("file", file)

  // Use XHR (not fetch) so we can report real upload progress.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open("POST", `${API}/analyze`)

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onUploadProgress) {
        onUploadProgress(Math.round((e.loaded / e.total) * 100))
      }
    }

    xhr.onload = () => {
      let body: unknown
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        body = null
      }
      if (xhr.status >= 200 && xhr.status < 300 && body) {
        resolve(body as AnalysisResult)
      } else {
        const detail =
          body && typeof body === "object" && "detail" in body
            ? String((body as { detail: unknown }).detail)
            : `Analysis failed (${xhr.status})`
        reject(new ApiRequestError(detail, xhr.status))
      }
    }

    xhr.onerror = () => reject(new ApiRequestError("Unable to reach the Lucent backend. Is it running?"))
    xhr.send(form)
  })
}

export async function getAnalysis(caseId: string): Promise<AnalysisResult> {
  const res = await fetch(`${API}/analysis/${encodeURIComponent(caseId)}`)
  if (!res.ok) throw new ApiRequestError(await extractErrorDetail(res), res.status)
  return res.json()
}

export function reportUrl(caseId: string): string {
  return `${API}/analysis/${encodeURIComponent(caseId)}/report`
}

export function exifReportUrl(caseId: string): string {
  return `${API}/analysis/${encodeURIComponent(caseId)}/exif-report`
}

export interface HealthStatus {
  status: string
  database: string
  model_available: boolean
  mock_mode: boolean
  version: string
}

export async function getHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API}/health`)
  if (!res.ok) throw new ApiRequestError(await extractErrorDetail(res), res.status)
  return res.json()
}
