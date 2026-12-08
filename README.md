# Lucent.AI — Multi-Layer Deepfake & Media Forensics Platform

Lucent.AI is an enterprise-grade digital media forensics and deepfake verification platform. Designed for cyber-investigators, trust & safety teams, and intelligence analysts, Lucent.AI executes multi-layer forensic inspection across spatial, spectral, temporal, neural, and container bitstream domains.

---

## Forensic Architecture & Detection Signals

Lucent.AI combines multiple independent forensic signals into a transparent, calibrated assessment:

1. **Primary Calibrated Visual Core (Xception Deepfake Classifier):**
   - Fine-tuned on high-resolution FaceForensics++ video datasets.
   - Evaluates primary facial crops (299x299) with calibrated logistic regression output.
2. **Auxiliary Neural Forensics (LucentCNN):**
   - Custom 5-block residual convolutional neural network (4.89M parameters) trained from scratch on 224x224 facial crops.
   - Operates as an independent diagnostic check to surface subtle manipulation artifacts.
3. **Spectral Frequency Forensics (FFT 2D Power Spectrum):**
   - Fast Fourier Transform (FFT) analysis detecting high-frequency synthetic anomalies, grid artifacts, and upsampling patterns.
4. **Container & Metadata Provenance (ExifTool Engine):**
   - In-depth bitstream inspection, codec header verification, frame-rate profiling, and EXIF sensor markers.
   - One-click metadata export to clipboard and styled forensic PDF reports.
5. **Temporal Motion & Optical Flow Analysis:**
   - Evaluates frame-to-frame facial jitter, boundary motion discrepancies, and background optical flow coherence.
6. **Multimodal LLM Reasoning:**
   - Deep reasoning on visual inconsistencies, lighting direction, reflections, and semantic anomalies.

---

## Tech Stack

- **Frontend:** Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS, Framer Motion, Radix UI, Lucide Icons
- **Backend:** FastAPI, Python 3.11, PyTorch, Torchvision, OpenCV, NumPy, SciPy, Motor (Async MongoDB), ReportLab
- **Database:** MongoDB

---

## Getting Started

### 1. Backend Setup

```bash
# Navigate to backend
cd "Lucent-main [backend]/Lucent-main/backend"

# Install dependencies
pip install -r requirements.txt

# Start FastAPI backend server
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Setup

```bash
# Install dependencies
npm install

# Run the Next.js development server
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

---

## Testing & Verification

```bash
# Run backend test suite
python -m pytest tests

# Run frontend typecheck
npx tsc --noEmit
```

---

## License & Forensic Notice

Lucent.AI media forensics provides probabilistic technical indicators for synthetic and manipulated media. It is designed as an investigative decision-support aid for forensic analysts.
