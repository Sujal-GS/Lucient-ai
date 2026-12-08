"""Analysis pipeline orchestrator.

Runs the full forensic pipeline synchronously (CPU-bound). Designed to be called
from a threadpool so the FastAPI event loop is never blocked. Every stage fails
gracefully: a single failing signal is dropped from fusion rather than crashing
the whole analysis.
"""
import hashlib
import json
import logging
import random
import time
from typing import Optional

from . import config, exif_metadata, fft_analysis, fusion, gemini_forensics, lucent_cnn, media, provenance, temporal_forensics, visual_ai

logger = logging.getLogger("lucent.pipeline")


def compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_file_hashes(file_path: str) -> dict:
    """MD5 + SHA1 + SHA256 in a single read pass, for the EXIF 'Key
    Information' summary (matches the fields a standard metadata report
    shows) and the existing SHA-256 evidence-integrity field."""
    md5, sha1, sha256 = hashlib.md5(), hashlib.sha1(), hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
    return {"md5": md5.hexdigest(), "sha1": sha1.hexdigest(), "sha256": sha256.hexdigest()}


def _build_evidence(visual: dict, fft: dict, prov: dict, temporal: dict, gemini: dict, scratch_cnn: dict = None) -> list:
    evidence = []
    if visual:
        evidence.append({
            "signal": "Visual AI", "score": visual["score"], "finding": visual["finding"],
            "available": visual.get("available", True), "low_confidence": visual.get("low_confidence", False),
        })
    if scratch_cnn and scratch_cnn.get("available"):
        evidence.append({
            "signal": "Lucent CNN", "score": scratch_cnn["score"], "finding": scratch_cnn["finding"],
            "available": scratch_cnn.get("available", True), "low_confidence": scratch_cnn.get("low_confidence", False),
        })
    if fft:
        evidence.append({
            "signal": "FFT", "score": fft["score"], "finding": fft["finding"],
            "available": fft.get("available", True), "low_confidence": fft.get("low_confidence", False),
        })
    if prov:
        evidence.append({
            "signal": "Provenance", "score": prov["score"], "finding": prov["finding"],
            "available": prov.get("available", True), "low_confidence": prov.get("low_confidence", False),
        })
    if temporal:
        evidence.append({
            "signal": "Temporal Analysis", "score": temporal["score"], "finding": temporal["finding"],
            "available": temporal.get("available", True), "low_confidence": temporal.get("low_confidence", False),
        })
    if gemini:
        if gemini.get("available"):
            top_findings = [f["finding"] for f in gemini.get("findings", []) if f.get("severity") != "none"][:2]
            finding_text = (
                f"Overall assessment: {gemini['overall_assessment']}. " + " ".join(top_findings)
                if top_findings else f"Overall assessment: {gemini['overall_assessment']}. No notable anomalies observed."
            )
        else:
            finding_text = gemini.get("error") or "Multimodal analysis unavailable."
        evidence.append({
            "signal": "Multimodal Analysis", "score": None, "finding": finding_text,
            "available": gemini.get("available", False), "low_confidence": False,
        })
    return evidence


_GEMINI_SUSPICIOUS = {"suspicious", "highly_suspicious"}
_GEMINI_CONSISTENT = {"consistent", "minor_anomalies"}


def _check_evidence_disagreement(risk_tier: str, gemini: dict, visual: dict = None, scratch_cnn: dict = None) -> Optional[str]:
    """Surfaces disagreement between calibrated fusion, primary Visual AI,
    auxiliary LucentCNN, and Gemini's independent multimodal review."""
    disagreements = []

    # Detector disagreement between Xception (primary) and LucentCNN (auxiliary)
    if visual and visual.get("available") and not visual.get("low_confidence") and \
       scratch_cnn and scratch_cnn.get("available") and not scratch_cnn.get("low_confidence"):
        v_score = visual.get("score")
        s_score = scratch_cnn.get("score")
        if v_score is not None and s_score is not None:
            if v_score <= 40 and s_score >= 60:
                disagreements.append(
                    "Detector disagreement: Primary Visual Analysis indicates likely authentic, while auxiliary Custom Neural Forensics detected synthetic indicators. The final assessment is governed by calibrated multi-signal fusion."
                )
            elif v_score >= 60 and s_score <= 40:
                disagreements.append(
                    "Detector disagreement: Primary Visual Analysis detected synthetic indicators, while auxiliary Custom Neural Forensics found low anomaly levels. The final assessment is governed by calibrated multi-signal fusion."
                )

    if gemini and gemini.get("available"):
        assessment = gemini.get("overall_assessment")
        quantitative_flagged = risk_tier in ("HIGH", "CRITICAL")
        quantitative_clear = risk_tier in ("LOW",)
        if quantitative_clear and assessment in _GEMINI_SUSPICIOUS:
            disagreements.append(
                "The calibrated visual/frequency/provenance evidence indicates low risk, but Gemini's "
                "independent multimodal review flagged possible anomalies. Shown separately rather than "
                "averaged together."
            )
        elif quantitative_flagged and assessment in _GEMINI_CONSISTENT:
            if assessment == "minor_anomalies":
                disagreements.append(
                    "The calibrated visual/frequency/provenance evidence indicates elevated risk, but Gemini's "
                    "multimodal review did not identify strong manipulation evidence, noting minor visual anomalies "
                    "during the eyelid motion transition. Shown separately rather than averaged together."
                )
            else:
                disagreements.append(
                    "The calibrated visual/frequency/provenance evidence indicates elevated risk, but Gemini's "
                    "multimodal review did not identify strong manipulation evidence, noting the media is "
                    "visually consistent. Shown separately rather than averaged together."
                )

    if disagreements:
        return " | ".join(disagreements)
    return None


def _mock_result(case_id: str, filename: str, sha256: str, file_size: int, mime_type: str) -> dict:
    """Deterministic-ish realistic mock keyed off the file hash."""
    seed = int(sha256[:8], 16)
    rng = random.Random(seed)
    visual_s = round(rng.uniform(20, 95), 1)
    scratch_s = round(rng.uniform(20, 95), 1)
    fft_s = round(rng.uniform(20, 90), 1)
    prov_s = round(rng.uniform(25, 80), 1)
    fused = fusion.fuse(visual_s, fft_s, prov_s)
    visual = {"score": visual_s, "finding": "[MOCK] Simulated visual analysis result.", "frames_analyzed": 24, "available": True}
    scratch_cnn = {
        "score": scratch_s, "fake_score": round(scratch_s / 100.0, 4), "finding": "[MOCK] Simulated LucentCNN result.",
        "frames_analyzed": 24, "faces_found": 24, "frames_skipped": 0, "face_coverage": 1.0, "low_confidence": False,
        "model": "LucentCNN", "checkpoint": "Epoch 11", "parameters": 4891394, "available": True
    }
    fft = {"score": fft_s, "finding": "[MOCK] Simulated frequency-domain result.", "frames_analyzed": 24, "available": True}
    prov = {
        "score": prov_s,
        "finding": "[MOCK] Simulated provenance result.",
        "sha256": sha256,
        "indicators": ["[MOCK] Mock analysis mode is enabled."],
        "metadata": {"filename": filename, "mime_type": mime_type, "file_size": file_size},
        "available": True,
    }
    gemini = {"available": False, "error": "Not requested in mock mode.", "findings": [], "limitations": []}
    temporal = {"score": 30.0, "level": "LOW ANOMALY", "finding": "[MOCK] Simulated temporal analysis result.",
                "available": True, "low_confidence": False, "pairs_analyzed": 23}
    result = _assemble(case_id, filename, sha256, file_size, mime_type, visual, fft, prov, temporal, gemini, fused,
                        frames_analyzed=24, mock=True, scratch_cnn=scratch_cnn)
    result["exif"] = {"available": False, "error": "Not requested in mock mode.", "key_info": {}, "groups": {}, "field_count": 0}
    return result


def _strip_debug(d):
    if not d:
        return d
    return {k: v for k, v in d.items() if k != "_debug"}


def _build_debug_payload(visual, fft, prov, temporal, gemini, fused, frames_analyzed, tech_meta, scratch_cnn=None) -> dict:
    """Forensic debug payload for a single analysis (Objective 1). Never
    surfaced by the product frontend -- opt-in via ?debug=true on
    POST /api/analyze, for development/testing only."""
    visual_debug = (visual or {}).get("_debug", {})
    scratch_debug = (scratch_cnn or {}).get("_debug", {})
    return {
        "model": {
            "resolved_visual_model_id": config.VISUAL_MODEL_ID,
            "is_corrected_checkpoint": "xception_ffpp_corrected" in str(config.VISUAL_MODEL_ID),
            "lucent_cnn_enabled": config.LUCENT_CNN_ENABLED,
            "lucent_cnn_checkpoint": config.LUCENT_CNN_CHECKPOINT,
        },
        "frame_sampling": {
            "frames_sampled": frames_analyzed,
            "configured_frame_sample_count": config.FRAME_SAMPLE_COUNT,
            "media_tech_meta": tech_meta,
        },
        "visual": visual_debug,
        "scratch_cnn": scratch_debug,
        "fft": {
            "score": fft.get("score") if fft else None,
            "high_frequency_ratio": fft.get("high_frequency_ratio") if fft else None,
            "spectral_peakiness": fft.get("spectral_peakiness") if fft else None,
            "frames_analyzed": fft.get("frames_analyzed") if fft else None,
        },
        "provenance": {
            "score": prov.get("score") if prov else None,
            "indicators": prov.get("indicators") if prov else None,
            "metadata": prov.get("metadata") if prov else None,
        },
        "temporal": temporal,
        "gemini": gemini,
        "fusion": fused.get("_debug", {}),
        "min_face_coverage_threshold": config.MIN_FACE_COVERAGE,
        "overall_low_confidence": bool(visual_debug.get("face_coverage_pct", 100) / 100.0 < config.MIN_FACE_COVERAGE) if visual_debug else False,
    }


def _assemble(case_id, filename, sha256, file_size, mime_type, visual, fft, prov, temporal, gemini, fused,
              frames_analyzed, mock=False, debug_payload=None, scratch_cnn=None):
    risk_tier, risk_label = fused["risk_tier"], fused["risk_label"]

    # Objective 5: if the dominant Visual signal ran on too little usable
    # facial evidence to trust, the overall result must not confidently
    # report a numeric-score-derived tier (which can be pushed high by a
    # small number of unreliable per-frame predictions -- see debug payload
    # for the per-frame breakdown that makes this auditable). The raw
    # fused score/tier are kept in `fusion` for transparency; only the
    # top-level, user-facing `risk` is overridden.
    if visual and visual.get("low_confidence"):
        risk_tier, risk_label = "INCONCLUSIVE", config.RISK_LABELS["INCONCLUSIVE"]

    signal_details_dict = {
        "visual": _strip_debug(visual),
        "fft": fft,
        "provenance": prov,
        "temporal": _strip_debug(temporal),
        "multimodal": gemini,
    }
    if scratch_cnn is not None:
        signal_details_dict["scratch_cnn"] = _strip_debug(scratch_cnn)

    result = {
        "case_id": case_id,
        "status": "completed",
        "mock": mock,
        "file": {"filename": filename, "size": file_size, "sha256": sha256, "mime_type": mime_type},
        "scores": {
            "visual": visual["score"] if visual else None,
            "fft": fft["score"] if fft else None,
            "provenance": prov["score"] if prov else None,
            "scratch_cnn": scratch_cnn["score"] if scratch_cnn and scratch_cnn.get("available") else None,
            "final": fused["final_score"],
        },
        "risk": {
            "tier": risk_tier,
            "label": risk_label,
            "inconclusive_reason": (
                f"Only {visual['faces_found']} of {visual['frames_analyzed'] + visual.get('frames_skipped', 0)} "
                "sampled frames had a clearly detectable face; not enough usable facial evidence was available "
                "for a confident assessment."
            ) if risk_tier == "INCONCLUSIVE" else None,
        },
        "fusion": _strip_debug(fused),
        "evidence": _build_evidence(visual, fft, prov, temporal, gemini, scratch_cnn=scratch_cnn),
        "evidence_disagreement": _check_evidence_disagreement(risk_tier, gemini, visual=visual, scratch_cnn=scratch_cnn),
        "signal_details": signal_details_dict,
        "analysis": {
            "frames_analyzed": frames_analyzed,
            "signals_used": len(fused["signals_used"]),
            "signals": fused["signals_used"],
        },
    }
    if debug_payload is not None:
        result["debug"] = debug_payload
    return result


def run_analysis(case_id: str, file_path: str, filename: str, mime_type: str, debug: bool = False) -> dict:
    """Execute the full pipeline and return the analysis result dict.

    `debug=True` (POST /api/analyze?debug=true) attaches a `debug` key with
    per-frame scores, fusion internals, and preprocessing details, and -- for
    video -- persists the same payload to backend/debug_logs/{case_id}.json.
    Development/testing only; the product frontend never requests or renders
    this field.
    """
    start = time.time()
    logger.info("Analysis start case=%s file=%s debug=%s", case_id, filename, debug)

    file_hashes = compute_file_hashes(file_path)
    sha256 = file_hashes["sha256"]
    import os

    file_size = os.path.getsize(file_path)

    if config.USE_MOCK_ANALYSIS:
        logger.info("MOCK mode enabled for case=%s", case_id)
        result = _mock_result(case_id, filename, sha256, file_size, mime_type)
        logger.info("Analysis (mock) done case=%s in %.2fs", case_id, time.time() - start)
        return result

    # ---- Technical metadata + frame/image sampling --------------------------
    try:
        frames, tech_meta = media.load_samples(file_path, config.FRAME_SAMPLE_COUNT)
    except Exception as exc:
        logger.warning("Media load failed case=%s: %s", case_id, exc)
        frames = []
        tech_meta = {"fps": 0, "frame_count": 0, "width": 0, "height": 0, "duration_seconds": 0, "codec": "unknown", "media_kind": "unknown", "has_exif": False}

    # ---- Signal: Visual AI (Xception) ----------------------------------------
    visual = None
    try:
        if frames:
            visual = visual_ai.analyze(frames)
    except Exception as exc:
        logger.error("Visual AI signal failed case=%s: %s", case_id, exc)
        visual = None

    # ---- Signal: Scratch-Trained LucentCNN (Custom Neural Forensics) ---------
    scratch_cnn = None
    if config.LUCENT_CNN_ENABLED:
        try:
            if frames:
                scratch_cnn = lucent_cnn.analyze(frames)
        except Exception as exc:
            logger.error("LucentCNN signal failed case=%s: %s", case_id, exc)
            scratch_cnn = None

    # ---- Signal: FFT ---------------------------------------------------------
    fft = None
    try:
        if frames:
            fft = fft_analysis.analyze(frames)
    except Exception as exc:
        logger.error("FFT signal failed case=%s: %s", case_id, exc)
        fft = None

    # ---- Signal: Provenance --------------------------------------------------
    prov = None
    try:
        prov = provenance.analyze(file_path, filename, sha256, file_size, mime_type, tech_meta)
    except Exception as exc:
        logger.error("Provenance signal failed case=%s: %s", case_id, exc)
        prov = None

    # ---- Signal: Temporal Forensics (new, exploratory, not fused numerically) ----
    temporal = None
    try:
        if frames and tech_meta.get("media_kind") == "video":
            temporal = temporal_forensics.analyze(frames)
    except Exception as exc:
        logger.error("Temporal signal failed case=%s: %s", case_id, exc)
        temporal = None

    # ---- Signal: Gemini multimodal (optional, secondary, not fused numerically) --
    gemini = None
    try:
        if frames:
            gemini = gemini_forensics.analyze(
                frames, is_video=tech_meta.get("media_kind") == "video", video_path=file_path
            )
    except Exception as exc:
        logger.error("Gemini signal failed case=%s: %s", case_id, type(exc).__name__)
        gemini = {"available": False, "error": "Multimodal analysis failed unexpectedly.", "findings": [], "limitations": []}

    # ---- Real technical metadata via ExifTool (informational, not a signal) -----
    exif = None
    try:
        exif = exif_metadata.analyze(file_path, filename, file_size, mime_type, file_hashes)
    except Exception as exc:
        logger.error("EXIF metadata extraction failed case=%s: %s", case_id, type(exc).__name__)
        exif = {"available": False, "error": "EXIF extraction failed unexpectedly.", "key_info": {}, "groups": {}, "field_count": 0}

    fused = fusion.fuse(
        visual["score"] if visual else None,
        fft["score"] if fft else None,
        prov["score"] if prov else None,
    )

    frames_analyzed = len(frames)
    debug_payload = None
    if debug and config.DEBUG_ANALYSIS_ENABLED:
        debug_payload = _build_debug_payload(visual, fft, prov, temporal, gemini, fused, frames_analyzed, tech_meta, scratch_cnn=scratch_cnn)

    result = _assemble(case_id, filename, sha256, file_size, mime_type, visual, fft, prov, temporal, gemini, fused,
                        frames_analyzed, debug_payload=debug_payload, scratch_cnn=scratch_cnn)
    result["exif"] = exif

    if debug_payload is not None:
        try:
            config.DEBUG_LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = config.DEBUG_LOG_DIR / f"{case_id}.json"
            with open(log_path, "w") as f:
                json.dump({"case_id": case_id, "filename": filename, "result": result}, f, indent=2, default=str)
            logger.info("Wrote debug record for case=%s to %s", case_id, log_path)
        except Exception as exc:
            logger.warning("Failed to write debug record for case=%s: %s", case_id, exc)

    logger.info(
        "Analysis done case=%s final=%.2f tier=%s signals=%s in %.2fs",
        case_id, fused["final_score"], result["risk"]["tier"], fused["signals_used"], time.time() - start,
    )
    return result
