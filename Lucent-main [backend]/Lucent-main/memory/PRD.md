# Lucent.AI — PRD

## Problem statement
Hackathon-ready AI-powered deepfake video forensic platform. Upload a video → analyze
across three signals (Visual AI, FFT frequency-domain, Provenance/metadata) → fuse into
a single 0-100 suspicion score + risk tier → show evidence matrix, Case ID, SHA-256 →
download a one-page PDF forensic report.

## User choices
- Visual AI: OpenCV computer-vision heuristics (no trained model).
- Database: MongoDB (cases, analysis_results).
- USE_MOCK_ANALYSIS toggle included (default false).
- Backend prioritized; user supplies own sample videos.

## Architecture
- Frontend: React + Tailwind + custom forensic dark theme. State machine upload→analyzing→result.
  Components in `frontend/src/components/lucent/`.
- Backend: FastAPI (`server.py`) + modular `lucent/` package:
  config.py, frames.py, visual_ai.py, fft_analysis.py, provenance.py, fusion.py, report.py, pipeline.py.
- Storage: MongoDB collections `cases`, `analysis_results`.
- PDF: ReportLab one-page report.

## Personas
- Hackathon judge / analyst uploading a clip to get a fast, credible forensic verdict.

## Core requirements (static)
- Endpoints: GET /api/health, POST /api/analyze, GET /api/analysis/{id}, GET /api/analysis/{id}/report.
- Three signals normalized 0-100, fused with weights 0.40/0.35/0.25 (renormalised if a signal missing).
- Risk tiers: LOW 0-24, MEDIUM 25-49, HIGH 50-74, CRITICAL 75-100 (config.RISK_THRESHOLDS).
- SHA-256 from real file bytes, visible in dashboard + PDF.
- Graceful per-signal failure; API reports which signals contributed.

## Implemented (2026-06-12)
- Full pipeline end-to-end (upload → SHA-256 → frames → visual/fft/provenance → fusion → tier → Mongo → dashboard → PDF). VERIFIED.
- Config-driven weights/thresholds/limits via `lucent/config.py` + backend `.env` (+ `.env.example`).
- Mock mode (hash-seeded realistic scores, labelled in UI + PDF).
- File validation (extension, MIME, size limit, empty), temp-file cleanup, controlled error messages.
- Frontend: UploadZone (drag/drop), AnalysisProgress timeline, VerdictCard, EvidenceMatrix, CaseMetadata + HashDisplay (copy), ReportButton. Responsive.
- Tests: `backend/tests/test_backend.py` (6) + `backend/tests/test_api.py` (added by testing agent) — 14 passing. Frontend e2e verified via Playwright.

## Accuracy + Benchmark update (2026-06-12)
- Visual AI upgraded to a pretrained HF deepfake classifier (dima806/deepfake_vs_real_image_detection, ViT); dynamic fake-index resolution; OpenCV heuristic fallback. `lucent/deepfake_model.py`, `lucent/media.py`.
- Pipeline now analyzes BOTH images and videos (media loader); provenance is EXIF-aware for images.
- Benchmark harness (`lucent/benchmark/`): dataset loader (dir real/fake or CSV manifest), predictors (lucent fusion vs single-model baseline), robustness perturbations (compression/resize/noise), metrics (precision/recall/F1/AUROC/accuracy via sklearn), runner, and JSON+HTML+PDF reports. CLI `scripts/run_benchmark.py`.
- BASELINE_MODEL_ID configurable → point at a real Xception FF++ checkpoint to compare vs Xception directly.
- Validated on a real tiny set (4 stock portraits vs 4 AI-generated faces): AUROC 1.0, honest F1 0.73 at threshold 0.5; reports written to /app/reports. torch CPU + transformers + scikit-learn installed.

## Known constraints
- Shared 9.8 GB disk (/app, /root venv, /data/db mongo, HF cache) — keep headroom; heavy pip installs can fill it (Mongo crashed once when it hit 100%, recovered).
- CPU ViT inference ~15-20s per video (model loads once per worker).


- P1: Real pretrained HuggingFace deepfake model option behind a flag (currently CV heuristics).
- P2: Case history / list view of past analyses.
- P2: Side-by-side compare of two clips (fake vs real) for the demo.
- P2: Race-safe Case ID via Mongo counters collection.

## Next tasks
- Provide 1 fake + 1 real rehearsed demo clip in sample_data/ and dry-run the 90s demo.
