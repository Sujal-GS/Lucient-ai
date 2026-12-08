# LUCENT.AI — Multi-Layer Deepfake & Media Forensics Platform

**Lucent.AI** is an enterprise-grade digital media forensics and deepfake verification platform. Designed for cyber-investigators, trust & safety teams, and intelligence analysts, it executes multi-layer forensic inspection across **spatial, spectral, temporal, neural, provenance, and multimodal LLM** domains—fusing calibrated signals into a transparent, auditable risk assessment.

---

## System Architecture

```mermaid
graph TD
    U["User / Analyst\nUploads Media"] --> FE["Next.js Frontend\n(App Router · Port 3000)"]
    FE -- "multipart/form-data\nPOST /api/analyze" --> BE["FastAPI Backend\n(Port 8000)"]
    BE --> DB[("MongoDB\nlucent_ai DB\nPort 27017")]
    BE --> P["Lucent Pipeline\nOrchestrator"]

    P --> S1["1. Visual AI\nXception CNN (299×299)"]
    P --> S2["2. LucentCNN\n5-Block Residual (224×224)"]
    P --> S3["3. Spectral FFT\n2D Hann-Windowed Spectrum"]
    P --> S4["4. Provenance\nMetadata & ExifTool"]
    P --> S5["5. Temporal\nFarneback Optical Flow"]
    P --> S6["6. Gemini 3.5 Flash\nMultimodal Reasoning"]

    S1 & S3 & S4 --> F["Calibrated Logistic Fusion\n(Threshold: 51.5 / 100)"]
    S2 & S5 & S6 --> EV["Independent Evidence Panel\n(Advisory + Disagreement Surfacing)"]
    F --> R["Risk Tier\nLOW · MEDIUM · HIGH · CRITICAL · INCONCLUSIVE"]
    F & EV & R --> BE
    BE --> FE
```

---

## Forensic Detection Signals

Lucent.AI runs **6 independent forensic signal pipelines** and separates **calibrated fused scoring** from **advisory evidence**:

| # | Signal | Method / Architecture | Role | Key Details |
|---|--------|-----------------------|------|-------------|
| 1 | **Visual AI (Primary)** | Xception CNN (fine-tuned on FaceForensics++ C23) | **Fused (99.78%)** | 299×299 Haar-cascade face crops, `0.6·mean + 0.4·P80` frame aggregation; OpenCV heuristic fallback |
| 2 | **LucentCNN** | Custom 5-block residual CNN (`[32,64,128,256,512]`, SiLU) | **Advisory** | **4.89M parameters** trained from scratch on 224×224 crops; surfaces detector disagreements |
| 3 | **Spectral Frequency** | 2D Fast Fourier Transform (FFT) | **Fused (0.22%)** | 256×256 Hann-windowed spectrum; measures outer-band HF ratio + spectral kurtosis |
| 4 | **Container & Provenance** | Bitstream, filename, codec, FPS, bitrate & ExifTool | **Fused (0.00%)** | 6 structural checks + Phil Harvey's `exiftool` deep atom inspection for PDF export |
| 5 | **Temporal Motion** | Farneback Dense Optical Flow | **Advisory** | Video-only; measures face-vs-background cosine motion coherence & jitter ratio |
| 6 | **Multimodal LLM** | Gemini 3.5 Flash | **Advisory** | 9 structured forensic categories on native video (≤20 MB) or 6 sampled frames |

---

## Calibrated Fusion & Risk Tiers

Rather than using hand-tuned weights, Lucent.AI uses a **frozen logistic regression model** calibrated on **6,720 validation samples** (`models/fusion_calibration.json`):

- **Decision Threshold:** `51.5` (on a `0–100` suspicion scale)
- **Risk Tiers:**
  - `0–24`: **LOW RISK**
  - `25–49`: **MEDIUM RISK**
  - `50–74`: **HIGH RISK**
  - `75–100`: **CRITICAL RISK**
  - `< 50%` face coverage: **INCONCLUSIVE** (prevents false confidence when faces aren't visible)
- **Evidence Disagreement Surfacing:** Explicitly flags when Xception vs. LucentCNN or Gemini vs. the calibrated score strongly diverge.

---

## Benchmark Performance

Evaluated on a **class-balanced 500-sample held-out test set** (250 real / 250 fake across all 5 FaceForensics++ manipulation types: *Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter*):

| Condition | Accuracy | Precision | Recall | F1 Score | AUROC |
|-----------|----------|-----------|--------|----------|-------|
| **Clean (Unaugmented)** | **89.0%** | 82.61% | **98.8%** | **89.98%** | **98.45%** |
| **JPEG Compression** | 86.8% | 80.87% | 96.4% | 87.96% | 96.11% |
| **Additive Noise** | 82.8% | 75.62% | 96.8% | 84.91% | 95.42% |
| **Resize + Downsample** | 75.4% | 67.12% | 99.6% | 80.19% | 89.47% |

---

## Tech Stack

- **Frontend:** Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS, Framer Motion, Radix UI, shadcn/ui, Lucide Icons
- **Backend:** FastAPI, Python 3.11, PyTorch, Torchvision, OpenCV, NumPy, SciPy, Motor (Async MongoDB), ReportLab
- **Database:** MongoDB (`lucent_ai`)
- **Multimodal AI:** Google Gemini 3.5 Flash API

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/` | API root and version info |
| `GET` | `/api/health` | Health check (MongoDB status, model load state, fusion calibration) |
| `POST` | `/api/analyze` | Upload media (`mp4, mov, avi, mkv, webm, m4v, jpg, jpeg, png, webp`, max 150 MB) and run full pipeline |
| `GET` | `/api/analysis/{case_id}` | Retrieve stored analysis result (`LUC-2026-XXXXXX`) |
| `GET` | `/api/analysis/{case_id}/report` | Download full forensic PDF report |
| `GET` | `/api/analysis/{case_id}/exif-report` | Download EXIF metadata PDF report |

---

## Project Structure

```text
LUCIENT_AI/
├── app/                              # Next.js App Router pages (/, /analyze, /about, /enterprise, /intelligence)
├── components/                       # UI components (hero, workflow diagram, bento grid, comparison slider, navbar, footer)
├── lib/                              # API client, risk tier helpers, TypeScript types
├── public/                           # Static assets & SVG icons
├── person3_cnn/                      # LucentCNN training, evaluation, and model architecture
├── preprocessing_pipeline/           # FaceForensics++ frame extraction, face detection, and cropping pipeline
└── Lucent-main [backend]/
    └── Lucent-main/backend/
        ├── server.py                 # FastAPI entrypoint
        ├── lucent/                   # Core forensic pipeline modules (visual_ai, lucent_cnn, fft_analysis, provenance, temporal_forensics, gemini_forensics, fusion, report)
        └── tests/                    # Backend API & model tests
```

---

## Getting Started

### Prerequisites
- **Node.js** 18+
- **Python** 3.11+
- **MongoDB** running on `mongodb://localhost:27017`

### 1. Backend Setup

```bash
cd "Lucent-main [backend]/Lucent-main/backend"
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

*(Configure `MONGO_URL`, `DB_NAME`, `CORS_ORIGINS`, and optional `GEMINI_API_KEY` in `Lucent-main [backend]/Lucent-main/backend/.env`.)*

### 2. Frontend Setup

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

---

## Testing & Verification

```bash
# Run backend test suite
cd "Lucent-main [backend]/Lucent-main/backend"
python -m pytest tests

# Run frontend typecheck
npx tsc --noEmit
```

---

## Forensic Notice

Lucent.AI provides probabilistic technical indicators for synthetic and manipulated media. It is designed as an investigative decision-support aid for forensic analysts rather than a standalone legal determination.
