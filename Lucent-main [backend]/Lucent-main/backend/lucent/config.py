"""Central configuration for Lucent.AI.

All tunable analysis parameters, fusion weights and risk thresholds live here so
they can be changed in one place rather than being scattered across the codebase.
Values are sourced from environment variables where appropriate.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent  # /app/backend
MODELS_DIR = BACKEND_DIR / "models"
HAARCASCADE_PATH = str(MODELS_DIR / "haarcascade_frontalface_default.xml")

# Load backend/.env regardless of entrypoint (server, benchmark CLI, training
# scripts). Previously only server.py loaded this, so calibrated weights
# persisted by calibrate_fusion.py silently never took effect outside the API
# process.
load_dotenv(BACKEND_DIR / ".env")


def _get_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _get_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


# ---- File validation ---------------------------------------------------------
MAX_FILE_SIZE_MB: int = _get_int("MAX_FILE_SIZE_MB", 150)
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
# Videos + the image formats the product flow supports (jpg/jpeg/png/webp).
# Previously video-only, which made /api/analyze reject every image upload
# even though lucent/pipeline.py and lucent/media.py already fully support
# images end to end.
SUPPORTED_EXTENSIONS = tuple(
    e.strip().lower().lstrip(".")
    for e in os.environ.get("SUPPORTED_EXTENSIONS", "mp4,mov,avi,mkv,webm,m4v,jpg,jpeg,png,webp").split(",")
    if e.strip()
)
SUPPORTED_MIME_PREFIXES = ("video/", "image/")

# ---- Analysis parameters ------------------------------------------------------
FRAME_SAMPLE_COUNT: int = _get_int("FRAME_SAMPLE_COUNT", 24)
USE_MOCK_ANALYSIS: bool = os.environ.get("USE_MOCK_ANALYSIS", "false").lower() in (
    "1",
    "true",
    "yes",
)

# ---- Fusion weights (0..1, will be renormalised over active signals) ----------
VISUAL_WEIGHT: float = _get_float("VISUAL_WEIGHT", 0.40)
FFT_WEIGHT: float = _get_float("FFT_WEIGHT", 0.35)
PROVENANCE_WEIGHT: float = _get_float("PROVENANCE_WEIGHT", 0.25)

# ---- Risk tiers ---------------------------------------------------------------
# Score is a 0-100 "suspicion" scale: 0 = low evidence of manipulation,
# 100 = high evidence of manipulation.
RISK_THRESHOLDS = {
    "LOW": (0, 24),
    "MEDIUM": (25, 49),
    "HIGH": (50, 74),
    "CRITICAL": (75, 100),
}

RISK_LABELS = {
    "LOW": "LOW RISK",
    "MEDIUM": "MEDIUM RISK",
    "HIGH": "HIGH RISK",
    "CRITICAL": "CRITICAL RISK",
    # Not a point on the 0-100 suspicion scale -- an override applied when
    # there isn't enough usable facial evidence to trust the computed score
    # (see MIN_FACE_COVERAGE / pipeline.py). Deliberately excluded from
    # RISK_THRESHOLDS/classify_risk, which only maps a numeric score.
    "INCONCLUSIVE": "INCONCLUSIVE",
}

# ---- Deep-learning models -----------------------------------------------------
# When enabled, the Visual AI signal uses a deepfake image classifier. Falls
# back to OpenCV heuristics if the model is unavailable.
USE_DL_MODEL: bool = os.environ.get("USE_DL_MODEL", "true").lower() in ("1", "true", "yes")
# Point to the fine-tuned FaceForensics++ Xception checkpoint by default so
# Lucent's own Visual signal is the SAME domain-tuned detector used as the
# internal single-model baseline (see backend/models/xception_ffpp). Previously
# this defaulted to an unrelated, un-tuned public HF model
# ("dima806/deepfake_vs_real_image_detection"), which meant the Visual signal
# inside the fusion pipeline was never actually evaluated in-domain -- it was a
# different, weaker detector than the one benchmarked as "baseline". The
# baseline system in scripts/run_benchmark.py is this same model run alone, so
# the comparison isolates the effect of fusion (Visual+FFT+Provenance) vs a
# single detector, not two different detectors.
# xception_ffpp_corrected/ was trained on the dataset-collision-bug-fixed
# extraction (see training/preprocess_ffpp.py output_stem() and
# training/verify_dataset.py). xception_ffpp/ (no suffix) is the OLD checkpoint
# trained on the corrupted dataset (only ~1/5 of the intended fake manipulation
# diversity physically existed) and must NOT be used as the current default --
# kept on disk only as an audit artifact.
_LOCAL_XCEPTION_CORRECTED = MODELS_DIR / "xception_ffpp_corrected"
_LOCAL_XCEPTION_OLD = MODELS_DIR / "xception_ffpp"
if _LOCAL_XCEPTION_CORRECTED.exists():
    _DEFAULT_MODEL_ID = str(_LOCAL_XCEPTION_CORRECTED)
elif _LOCAL_XCEPTION_OLD.exists():
    _DEFAULT_MODEL_ID = str(_LOCAL_XCEPTION_OLD)
else:
    _DEFAULT_MODEL_ID = "dima806/deepfake_vs_real_image_detection"
VISUAL_MODEL_ID: str = os.environ.get("VISUAL_MODEL_ID", _DEFAULT_MODEL_ID)
BASELINE_MODEL_ID: str = os.environ.get("BASELINE_MODEL_ID", _DEFAULT_MODEL_ID)
# Crop the primary face before classification (deepfake models are face-centric).
FACE_CROP_FOR_MODEL: bool = os.environ.get("FACE_CROP_FOR_MODEL", "true").lower() in ("1", "true", "yes")

# ---- Scratch-Trained LucentCNN (Custom Neural Forensics) ----------------------
LUCENT_CNN_ENABLED: bool = os.environ.get("LUCENT_CNN_ENABLED", "true").lower() in ("1", "true", "yes")
_ROOT_DIR = BACKEND_DIR.parent.parent.parent
_DEFAULT_LUCENT_CNN_CKPT = _ROOT_DIR / "person3_cnn/models/best_lucent_cnn.pt"
if not _DEFAULT_LUCENT_CNN_CKPT.exists():
    _DEFAULT_LUCENT_CNN_CKPT = MODELS_DIR / "best_lucent_cnn.pt"
LUCENT_CNN_CHECKPOINT: str = os.environ.get("LUCENT_CNN_CHECKPOINT", str(_DEFAULT_LUCENT_CNN_CKPT))

# Minimum fraction of sampled frames that must have a detected face for the
# Visual signal (and therefore the overall analysis, since Visual carries
# ~99.78% of fusion weight) to be reported with normal confidence. Below this,
# visual_ai.py sets low_confidence=True and pipeline.py overrides the overall
# risk tier to INCONCLUSIVE rather than reporting a numeric score computed
# from mostly-missing facial evidence as if it were reliable.
MIN_FACE_COVERAGE: float = _get_float("MIN_FACE_COVERAGE", 0.5)

# Enables the optional forensic debug payload on /api/analyze (query param
# ?debug=true). Exposes internal model name, per-frame scores, and fusion
# internals for development/testing -- never surfaced by the product frontend.
DEBUG_ANALYSIS_ENABLED: bool = os.environ.get("DEBUG_ANALYSIS_ENABLED", "true").lower() in ("1", "true", "yes")
DEBUG_LOG_DIR = BACKEND_DIR / "debug_logs"

# ---- Gemini multimodal evidence (optional, secondary signal) -----------------
# NOT a numeric fusion input yet -- Gemini has not been benchmarked on our
# dataset, so its output is displayed as independent structured evidence
# rather than blended into the calibrated Visual/FFT/Provenance score. See
# lucent/gemini_forensics.py. Missing/invalid key or any API failure must
# degrade gracefully -- the rest of the pipeline never depends on this.
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
GEMINI_ENABLED: bool = bool(GEMINI_API_KEY) and os.environ.get("GEMINI_ENABLED", "true").lower() in ("1", "true", "yes")
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_MAX_FRAMES: int = _get_int("GEMINI_MAX_FRAMES", 6)
GEMINI_TIMEOUT_MS: int = _get_int("GEMINI_TIMEOUT_MS", 25000)
# Videos at or below this size get sent to Gemini natively (real motion/audio
# understanding -- catches things sparse independent JPEG frames structurally
# cannot, e.g. unnatural motion from image-to-video generation). Larger videos
# fall back to the sparse-frame approach to keep hackathon latency reasonable.
GEMINI_NATIVE_VIDEO_MAX_BYTES: int = _get_int("GEMINI_NATIVE_VIDEO_MAX_BYTES", 20 * 1024 * 1024)
GEMINI_VIDEO_TIMEOUT_MS: int = _get_int("GEMINI_VIDEO_TIMEOUT_MS", 60000)

# ---- EXIF/technical metadata (via the real, open-source ExifTool binary) -----
# Runs Phil Harvey's ExifTool (https://exiftool.org, installed separately --
# NOT bundled/vendored) against the ORIGINAL uploaded file for a detailed,
# real technical-metadata dump (container atoms, encoder info, hashes, etc.)
# shown to the user on request. Purely informational/provenance-supporting --
# never used as a fake/real signal. Degrades to unavailable if the binary
# isn't installed on a given deployment.
def _find_exiftool() -> str:
    import shutil
    found = shutil.which("exiftool") or shutil.which("ExifTool")
    if found:
        return found
    # Common Windows winget install location (OliverBetz.ExifTool), for
    # environments where PATH hasn't been refreshed since install.
    win_default = Path.home() / "AppData" / "Local" / "Programs" / "ExifTool" / "ExifTool.exe"
    if win_default.exists():
        return str(win_default)
    return ""


EXIFTOOL_PATH: str = os.environ.get("EXIFTOOL_PATH", "") or _find_exiftool()
EXIFTOOL_TIMEOUT_S: int = _get_int("EXIFTOOL_TIMEOUT_S", 15)

# Classification decision threshold on the 0-100 suspicion scale: a sample with
# score >= CLASSIFY_THRESHOLD is predicted FAKE (used for precision/recall/F1).
# Calibrated on validation data by training/calibrate_fusion.py.
CLASSIFY_THRESHOLD: float = _get_float("CLASSIFY_THRESHOLD", 50.0)

# Separate decision threshold for the single-model ("baseline") benchmark
# system, calibrated independently on validation data using only the visual
# score. The benchmark previously reused CLASSIFY_THRESHOLD (Lucent's fused-
# score threshold) for the baseline too, which is not a fair per-system
# operating point even when it doesn't change the qualitative result.
BASELINE_CLASSIFY_THRESHOLD: float = _get_float("BASELINE_CLASSIFY_THRESHOLD", 50.0)

# Media types the analysis pipeline understands.
IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff")
VIDEO_EXTENSIONS = ("mp4", "mov", "avi", "mkv", "webm", "m4v")

VERSION = "1.1.0"


def classify_risk(final_score: float) -> str:
    """Map a 0-100 suspicion score to a risk tier."""
    score = max(0.0, min(100.0, float(final_score)))
    for tier, (low, high) in RISK_THRESHOLDS.items():
        if low <= score <= high:
            return tier
    return "CRITICAL"
