"""FFT / frequency-domain signal.

Manipulated and generatively-synthesised imagery often exhibits abnormal
frequency-domain characteristics: excess high-frequency energy, periodic grid
("checkerboard") artefacts from upsampling layers, or an unnaturally flat
spectral fall-off. This module performs a lightweight 2-D FFT on sampled frames,
measures the high-frequency energy ratio and spectral-peak irregularity, and
aggregates the result into a single 0-100 anomaly score.

This is an *indicator*, not proof: frequency anomalies can also arise from
compression or legitimate post-processing.
"""
import logging
from typing import List

import cv2
import numpy as np

logger = logging.getLogger("lucent.fft")


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _frame_metrics(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256)).astype(np.float32)

    # Hann window to reduce spectral leakage from image borders.
    win = np.outer(np.hanning(256), np.hanning(256))
    f = np.fft.fftshift(np.fft.fft2(gray * win))
    mag = np.abs(f)
    logmag = np.log1p(mag)

    # Radial coordinate grid.
    cy, cx = 128, 128
    yy, xx = np.ogrid[:256, :256]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_norm = r / r.max()

    total_energy = float(logmag.sum()) + 1e-6
    high_mask = r_norm > 0.55
    high_ratio = float(logmag[high_mask].sum()) / total_energy  # fraction in outer band

    # Spectral-peak irregularity: excess kurtosis of the high-frequency band
    # highlights periodic upsampling spikes.
    hf = logmag[high_mask]
    hf_norm = (hf - hf.mean()) / (hf.std() + 1e-6)
    peakiness = float(np.mean(hf_norm ** 4))  # kurtosis-like

    return high_ratio, peakiness


def analyze(frames: List[np.ndarray]) -> dict:
    ratios: List[float] = []
    peaks: List[float] = []
    for frame in frames:
        try:
            hr, pk = _frame_metrics(frame)
            ratios.append(hr)
            peaks.append(pk)
        except Exception as exc:
            logger.warning("FFT frame error: %s", exc)

    if not ratios:
        return {
            "score": 30.0,
            "finding": "Frequency-domain analysis could not be completed on the sampled frames.",
            "frames_analyzed": 0,
            "available": True,
            "low_confidence": True,
        }

    mean_ratio = float(np.mean(ratios))
    mean_peak = float(np.mean(peaks))

    # Map heuristics to a 0-100 anomaly score. Natural video typically has a
    # high-frequency band ratio around 0.30-0.42; higher values and strong
    # spectral peaks push the score up.
    ratio_score = _clamp((mean_ratio - 0.30) / 0.20 * 100.0)
    peak_score = _clamp((mean_peak - 3.0) / 6.0 * 100.0)
    score = _clamp(0.65 * ratio_score + 0.35 * peak_score)

    if score >= 75:
        finding = "Pronounced frequency-domain irregularities detected, consistent with generative upsampling artefacts."
    elif score >= 50:
        finding = "Elevated frequency-domain irregularities detected; spectrum deviates from typical natural-video characteristics."
    elif score >= 25:
        finding = "Mild frequency-domain deviations observed; not strongly indicative on their own."
    else:
        finding = "Frequency spectrum is consistent with unmanipulated natural video."

    return {
        "score": round(score, 1),
        "finding": finding,
        "frames_analyzed": len(ratios),
        "high_frequency_ratio": round(mean_ratio, 4),
        "spectral_peakiness": round(mean_peak, 3),
        "available": True,
        "low_confidence": False,
    }
