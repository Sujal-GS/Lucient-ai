# Lucent.AI — AI-Powered Media Forensics

Lucent.AI analyzes an uploaded video and produces a forensic-style assessment of
whether the video is potentially manipulated or authentic. It fuses **three
forensic signals** into a single risk verdict:

1. **Visual AI** — a **pretrained Hugging Face deepfake image classifier**
   (`dima806/deepfake_vs_real_image_detection` by default) scores the primary face
   crop of each sampled frame; falls back to OpenCV artefact heuristics if the
   model is unavailable.
2. **FFT / Frequency-domain** — 2-D FFT anomaly detection (high-frequency energy
   ratio, spectral peakiness) associated with generated imagery.
3. **Provenance / Metadata** — SHA-256 hash, file size, MIME, container metadata,
   filename & resolution provenance indicators.

> Lucent.AI is an **evidence / risk assessment tool**, not an absolute truth
> oracle. Scores indicate the *likelihood* of manipulation.

## Architecture

```
React (Tailwind dashboard)
        ↓  REST
FastAPI  /api/analyze  /api/analysis/{id}  /api/health
        ↓
Analysis Pipeline
   ├── Visual AI      (lucent/visual_ai.py)
   ├── FFT            (lucent/fft_analysis.py)
   └── Provenance     (lucent/provenance.py)
              ↓
          Fusion      (lucent/fusion.py)  → 0-100 score
              ↓
          Risk Tier   (LOW / MEDIUM / HIGH / CRITICAL)
              ↓
          MongoDB (cases, analysis_results)  +  PDF report (lucent/report.py)
```

## Risk tiers (0-100 suspicion scale)

| Score | Tier |
|------:|------|
| 0–24  | LOW |
| 25–49 | MEDIUM |
| 50–74 | HIGH |
| 75–100| CRITICAL |

`0 = low evidence of manipulation`, `100 = high evidence of manipulation`.

## API

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/api/health` | Service / DB / model status |
| POST | `/api/analyze` | Upload a video (multipart `file`) → full analysis |
| GET  | `/api/analysis/{case_id}` | Retrieve a stored analysis |
| GET  | `/api/analysis/{case_id}/report` | Download the one-page PDF report |

Swagger docs: `/docs`.

## Running (this environment)

Backend and frontend are managed by **supervisor** and already running.

```bash
sudo supervisorctl restart backend    # after .env / dependency changes
sudo supervisorctl restart frontend
```

Backend serves on `0.0.0.0:8001` (all routes prefixed `/api`). The frontend uses
`REACT_APP_BACKEND_URL` from `frontend/.env`.

### Standalone (clean machine)

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8001 --reload

# Frontend
cd frontend
yarn install
yarn start
```

## Configuration

All tunables live in `backend/.env` (see `backend/.env.example`) and
`backend/lucent/config.py`:

`MAX_FILE_SIZE_MB`, `SUPPORTED_EXTENSIONS`, `FRAME_SAMPLE_COUNT`,
`VISUAL_WEIGHT`, `FFT_WEIGHT`, `PROVENANCE_WEIGHT`, `USE_MOCK_ANALYSIS`.

Risk thresholds are centralised in `config.RISK_THRESHOLDS`.

## Model setup

- **Visual AI (deep learning)**: uses a pretrained Hugging Face deepfake image
  classifier — default `dima806/deepfake_vs_real_image_detection` (ViT). Weights
  (~330 MB) download once on first use to `~/.cache/huggingface`. Requires
  `torch` (CPU build) + `transformers` (in `requirements.txt`). The "fake" class
  index is resolved dynamically from the model's `id2label` so the probability is
  never inverted. Set `USE_DL_MODEL="false"` to force the heuristic path, or
  `VISUAL_MODEL_ID` to swap models.
- **Face detection**: OpenCV Haar cascade bundled at
  `backend/models/haarcascade_frontalface_default.xml` (no runtime download).
- No model is trained/fine-tuned.

> Disk note: the deep-learning stack (torch CPU + a ViT checkpoint) needs ~2.5 GB.

## Benchmark — Lucent (fusion) vs single-model baseline

Compares Lucent's multi-signal fusion against a traditional single-model detector
using **precision, recall, F1 and AUROC**, plus **robustness** under compression,
resize and gaussian noise. Works on images and/or videos.

```bash
cd backend
python scripts/run_benchmark.py --data /app/sample_data --out /app/reports
# quick balanced subset + specific conditions:
python scripts/run_benchmark.py --data manifest.csv --limit 20 --conditions clean,noise --threshold 0.5
```

**Dataset layout** — either:
- a directory with `real/` and `fake/` subfolders (videos and/or images), or
- a manifest CSV with columns `path,label` (label = `real`/`fake` or `0`/`1`).

Point `BASELINE_MODEL_ID` at a real Xception FaceForensics++ checkpoint to compare
against Xception specifically; by default the baseline uses the same detector so
the benchmark isolates the contribution of Lucent's fusion layer.

**Outputs** (in `--out`): `benchmark_results.json`, `benchmark_report.html`,
`benchmark_report.pdf`, plus a printed metrics table. AUROC is
threshold-independent; F1/precision/recall use `CLASSIFY_THRESHOLD`. The report
states observed metrics only and makes no a-priori claim of superiority.

`sample_data/` ships with a tiny smoke set (real stock portraits vs AI-generated
faces) so the harness can be validated before FaceForensics++ data is supplied.

## Mock mode

Set `USE_MOCK_ANALYSIS="true"` in `backend/.env` and restart the backend. The API
returns realistic simulated scores (hash-seeded) with the **identical contract**,
so frontend work can proceed without the CV pipeline. Mock results are clearly
labelled `MOCK ANALYSIS MODE` in the UI and PDF. **Do not present mock output as
real analysis.**

## Sample data

Place test videos in `sample_data/` (e.g. `fake_*.mp4`, `real_*.mp4`). Sample
videos are not bundled — supply 2–3 known-fake and 2–3 known-real clips to
rehearse the demo.

## Tests

```bash
cd backend && python -m pytest tests -q
```

Covers risk tiers, fusion (three / two signals), SHA-256 and provenance scoring.
