"""Provenance / metadata forensic signal.

Examines file-level information (SHA-256, size, filename, extension, MIME type)
and container/technical metadata (resolution, fps, codec, duration, encoder tags) for
provenance indicators. Missing metadata is treated as *limited provenance* rather
than proof of manipulation. Produces a 0-100 suspicion score.
"""
import logging
import os
import re

from . import config

logger = logging.getLogger("lucent.provenance")

# Strict word-boundary tokens frequently associated with synthetic / manipulated media.
_SUSPICIOUS_TOKENS = (
    r"deepfake",
    r"faceswap",
    r"face_swap",
    r"faceshifter",
    r"neuraltextures",
    r"f2f",
    r"swap",
    r"fake",
    r"synthetic",
    r"generated",
    r"gan",
    r"wombo",
    r"reface",
    r"diffusion",
    r"stablediffusion",
    r"stable_diffusion",
    r"midjourney",
    r"dall-e",
    r"dalle",
    r"sora",
    r"runway",
    r"pika",
    r"kling",
    r"luma",
    r"animatediff",
    r"comfyui",
    r"automatic1111",
)

# Standard resolutions commonly emitted by generative pipelines and neural engines.
_SYNTHETIC_RESOLUTIONS = {
    (256, 256), (512, 512), (768, 768), (1024, 1024),
    (256, 512), (512, 256), (128, 128), (576, 1024), (1024, 576),
    (720, 720), (1080, 1080),
}


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def analyze(
    file_path: str,
    filename: str,
    sha256: str,
    file_size: int,
    mime_type: str,
    tech_meta: dict,
) -> dict:
    indicators = []
    score = 25.0  # neutral baseline: standard limited provenance for web/social media files

    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    name_lower = filename.lower()

    # 1) Suspicious filename tokens (strict word boundary matching).
    matched_tokens = []
    for token in _SUSPICIOUS_TOKENS:
        # Match as discrete token or separated by delimiters (_, -, ., space, digits)
        pattern = rf"(?:\b|_|-|\d){token}(?:\b|_|-|\d)"
        if re.search(pattern, name_lower) or name_lower.startswith(f"{token}_") or name_lower.endswith(f"_{token}"):
            matched_tokens.append(token.replace("\\", ""))
    
    if matched_tokens:
        score += 28.0
        unique_tokens = sorted(set(matched_tokens))
        indicators.append(f"Filename contains provenance-relevant token(s): {', '.join(unique_tokens)}.")

    # 2) Resolution typical of generative pipelines.
    res = (tech_meta.get("width", 0), tech_meta.get("height", 0))
    if res in _SYNTHETIC_RESOLUTIONS:
        score += 16.0
        indicators.append(f"Resolution {res[0]}x{res[1]} matches canonical dimensions emitted by generative synthesis models.")
    elif res[0] and res[1] and res[0] == res[1]:
        score += 8.0
        indicators.append("Square 1:1 aspect ratio detected, atypical for standard camera-captured video sensors.")

    # 3) Container & Codec Check.
    codec = (tech_meta.get("codec") or "").lower()
    if not codec or codec in ("unknown", "\x00\x00\x00\x00"):
        score += 10.0
        indicators.append("Container codec metadata is missing, stripped, or unreadable.")
    else:
        indicators.append(f"Container video stream encoded with '{codec}' codec.")

    # 4) Frame rate inspection.
    fps = tech_meta.get("fps", 0) or 0
    if fps:
        if fps < 10 or fps > 65:
            score += 10.0
            indicators.append(f"Atypical non-standard frame rate ({fps} fps) for authentic video capture hardware.")
        elif fps in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0):
            score -= 3.0  # Reward standard broadcast/sensor frame rates

    # 5) Bitrate / File size density check.
    duration = tech_meta.get("duration_seconds", 0) or 0
    if duration > 0 and file_size > 0:
        bitrate_kbps = (file_size * 8) / (duration * 1000)
        if bitrate_kbps < 80:
            score += 8.0
            indicators.append(f"Abnormally low stream bitrate ({bitrate_kbps:.1f} kbps), indicating aggressive recompression or synthetic artifacting.")

    # 6) Media-specific EXIF / Sensor provenance notes.
    if tech_meta.get("media_kind") == "image":
        if tech_meta.get("has_exif"):
            score -= 10.0
            indicators.append("EXIF camera sensor metadata is present, providing verifiable capture provenance.")
        else:
            score += 6.0
            indicators.append("No EXIF camera metadata found; origin cannot be traced to a physical optical sensor.")
    else:
        if tech_meta.get("has_exif"):
            score -= 6.0
            indicators.append("Container metadata contains embedded capture track information.")
        else:
            indicators.append("Container metadata does not contain raw optical sensor tags (standard for web video containers).")

    score = _clamp(score)

    if score >= 60:
        finding = "Multiple provenance indicators associated with synthetic generation or heavy container manipulation detected."
    elif score >= 40:
        finding = "Some provenance anomalies detected; file origin cannot be independently verified from container headers."
    else:
        finding = "Container and file structure appear internally consistent; no suspicious provenance anomalies detected."

    return {
        "score": round(score, 1),
        "finding": finding,
        "sha256": sha256,
        "indicators": indicators,
        "metadata": {
            "filename": filename,
            "extension": ext,
            "mime_type": mime_type,
            "file_size": file_size,
            "resolution": f"{res[0]}x{res[1]}" if res[0] else "unknown",
            "fps": fps,
            "codec": tech_meta.get("codec", "unknown"),
            "duration_seconds": duration,
        },
        "available": True,
        "low_confidence": False,
    }
