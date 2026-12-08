"""Gemini multimodal forensic evidence (optional, secondary signal).

Gemini is NOT a fake/real detector here and its output is NOT blended into
the calibrated numeric fusion score (see lucent/fusion.py) -- it has not been
benchmarked on our dataset, so folding it into Visual/FFT/Provenance's
validated logistic model would be an unvalidated, unjustified weight
invention. Instead this module asks Gemini for structured, falsifiable
observations across specific forensic categories (facial/temporal/lighting
consistency, artifacts) on a handful of representative frames, and the result
is surfaced as independent evidence the fusion result can be compared against
-- including cases where they disagree, which is itself useful signal for a
human reviewer.

Design constraints (see task spec):
  - Optional: missing/invalid GEMINI_API_KEY or any API failure must degrade
    to `{"available": False, ...}` without raising -- the rest of the
    pipeline (Visual/FFT/Provenance/Fusion) must keep working.
  - Server-side only: the API key never reaches the frontend.
  - Not a blind detector: the prompt explicitly forbids a fake/real verdict
    or a fake-probability percentage; it asks for named, falsifiable
    forensic observations with per-finding confidence instead.
"""
import logging
from typing import List, Optional

import cv2
import numpy as np

from . import config

logger = logging.getLogger("lucent.gemini")

_client = None
_client_load_attempted = False

_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_assessment": {
            "type": "string",
            "enum": ["consistent", "minor_anomalies", "suspicious", "highly_suspicious"],
        },
        "confidence": {"type": "number"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "facial_consistency", "temporal_consistency", "unnatural_motion",
                            "lighting_consistency", "shadows_reflections", "scene_transitions",
                            "visual_continuity", "synthetic_generation_artifacts", "contextual_anomalies",
                        ],
                    },
                    "severity": {"type": "string", "enum": ["none", "low", "moderate", "high"]},
                    "confidence": {"type": "number"},
                    "finding": {"type": "string"},
                },
                "required": ["category", "severity", "confidence", "finding"],
            },
        },
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["overall_assessment", "confidence", "findings", "limitations"],
}

_PROMPT_TEMPLATE = """You are assisting a digital media forensics tool that combines several independent evidence sources. You are ONE evidence source among several (a specialized visual classifier and a frequency-domain analyzer already run separately) -- you are not being asked to render a final verdict.

You are shown {media_description}.

Examine ONLY the following forensic categories and report specific, falsifiable observations:
- facial_consistency: does facial geometry/identity stay consistent{across_what}?
- temporal_consistency: do changes over time look physically plausible? (only assessable with real motion, e.g. native video -- say so if you cannot judge this from static frames)
- unnatural_motion: any motion that looks physically implausible, or (for video) signs the motion itself was synthetically generated on top of a real/static image (e.g. limited motion range, breathing-like pulsing, unnatural parallax, subtle warping, looping)?
- lighting_consistency: does lighting/shadow direction stay consistent{across_what}?
- shadows_reflections: are shadows and reflections physically consistent?
- scene_transitions: any abrupt or inconsistent scene elements?
- visual_continuity: general continuity of background/objects{across_what}?
- synthetic_generation_artifacts: blending seams, warping, texture irregularities, GAN/diffusion-style artifacts?
- contextual_anomalies: anything else contextually implausible?

STRICT RULES:
- Do NOT state whether the media is "fake", "real", "AI-generated", or give any fake/real probability or percentage. That determination is made elsewhere by combining multiple evidence sources -- it is not your role.
- Only report categories where you have an actual observation. If nothing notable, use severity "none" and say so plainly.
- If a category cannot be judged from what you were given (e.g. temporal/motion categories from static frames alone), say so explicitly in `limitations` rather than guessing.
- `confidence` values are YOUR confidence in the observation itself (0-1), not a fake-probability.
- Be specific and grounded in what is visible/audible -- do not speculate about information not present.
"""


def _get_client():
    global _client, _client_load_attempted
    if _client_load_attempted:
        return _client
    _client_load_attempted = True
    if not config.GEMINI_ENABLED:
        return None
    try:
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
        logger.info("Gemini client initialized (model=%s)", config.GEMINI_MODEL)
    except Exception as exc:
        logger.warning("Gemini client init failed (Gemini will be unavailable): %s", type(exc).__name__)
        _client = None
    return _client


def _select_frames(frames: List[np.ndarray], max_frames: int) -> List[np.ndarray]:
    if len(frames) <= max_frames:
        return frames
    idx = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
    return [frames[i] for i in idx]


def _encode_jpeg(frame: np.ndarray) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes() if ok else None


def _unavailable(reason: str) -> dict:
    return {
        "available": False,
        "error": reason,
        "overall_assessment": None,
        "confidence": None,
        "findings": [],
        "limitations": [],
        "model": config.GEMINI_MODEL,
    }


def _call_gemini(client, types, parts: list, media_description: str, across_what: str, timeout_ms: int) -> dict:
    prompt = _PROMPT_TEMPLATE.format(media_description=media_description, across_what=across_what)
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[*parts, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_RESPONSE_SCHEMA,
            http_options=types.HttpOptions(timeout=timeout_ms),
        ),
    )
    import json
    return json.loads(response.text)


def analyze(frames: List[np.ndarray], is_video: bool, video_path: Optional[str] = None) -> dict:
    """Return structured multimodal forensic evidence, or an `available: False`
    payload if Gemini is disabled/unreachable. Never raises.

    For videos at or below GEMINI_NATIVE_VIDEO_MAX_BYTES, sends the actual
    video file (real motion + audio understanding -- catches things sparse
    independent JPEG frames structurally cannot, such as unnatural motion from
    image-to-video generation applied to an otherwise-real photo). Falls back
    to sparse representative frames for large videos, images, or if native
    video analysis errors.
    """
    if not config.GEMINI_ENABLED:
        return _unavailable("Gemini is not configured (no GEMINI_API_KEY).")

    client = _get_client()
    if client is None:
        return _unavailable("Gemini client could not be initialized.")

    try:
        from google.genai import types
    except Exception as exc:
        return _unavailable(f"Gemini SDK unavailable: {type(exc).__name__}")

    # ---- Preferred path: native video (real motion/audio) --------------------
    if is_video and video_path:
        try:
            import os
            size = os.path.getsize(video_path)
        except OSError:
            size = None
        if size is not None and size <= config.GEMINI_NATIVE_VIDEO_MAX_BYTES:
            try:
                with open(video_path, "rb") as f:
                    video_bytes = f.read()
                ext = video_path.rsplit(".", 1)[-1].lower()
                mime = f"video/{'mp4' if ext not in ('mov', 'webm', 'avi', 'mkv') else ext}"
                part = types.Part.from_bytes(data=video_bytes, mime_type=mime)
                data = _call_gemini(
                    client, types, [part],
                    media_description="the full video, including its actual motion and audio",
                    across_what=" throughout the video",
                    timeout_ms=config.GEMINI_VIDEO_TIMEOUT_MS,
                )
                return _finalize(data, mode="native_video", frames_analyzed=None)
            except Exception as exc:
                logger.warning("Gemini native video analysis failed, falling back to frames: %s", type(exc).__name__)
                # fall through to frame-based path below

    # ---- Fallback: sparse representative frames ------------------------------
    if not frames:
        return _unavailable("No frames were available to analyze.")

    selected = _select_frames(frames, config.GEMINI_MAX_FRAMES)
    parts = []
    for frame in selected:
        jpeg = _encode_jpeg(frame)
        if jpeg:
            parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))

    if not parts:
        return _unavailable("Frames could not be encoded for analysis.")

    media_description = (
        f"{len(parts)} frames sampled in temporal order across the video (of {len(frames)} total sampled frames) "
        "-- these are STATIC independent images, not the actual video; you cannot observe real motion from them"
        if is_video and len(selected) > 1
        else f"{len(parts)} still image(s)"
    )
    try:
        data = _call_gemini(
            client, types, parts,
            media_description=media_description,
            across_what=" across these frames" if len(parts) > 1 else "",
            timeout_ms=config.GEMINI_TIMEOUT_MS,
        )
    except Exception as exc:
        logger.warning("Gemini analysis failed: %s", type(exc).__name__)
        return _unavailable(f"Gemini analysis failed ({type(exc).__name__}).")

    return _finalize(data, mode="sampled_frames", frames_analyzed=len(parts))


def _finalize(data: dict, mode: str, frames_analyzed: Optional[int]) -> dict:
    return {
        "available": True,
        "error": None,
        "overall_assessment": data.get("overall_assessment"),
        "confidence": data.get("confidence"),
        "findings": data.get("findings", []),
        "limitations": data.get("limitations", []) + [
            "AI-assisted contextual analysis is not conclusive evidence and is not "
            "combined numerically with the calibrated forensic score."
        ],
        "model": config.GEMINI_MODEL,
        "analysis_mode": mode,  # "native_video" (real motion/audio) or "sampled_frames" (static images only)
        "frames_analyzed": frames_analyzed,
    }
