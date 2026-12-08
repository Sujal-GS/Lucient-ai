"""Basic backend tests for Lucent.AI.

Run:  cd /app/backend && python -m pytest tests -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lucent import config, fusion  # noqa: E402


# ---- Risk tier boundaries ----------------------------------------------------
def test_risk_tiers_boundaries():
    assert config.classify_risk(0) == "LOW"
    assert config.classify_risk(24) == "LOW"
    assert config.classify_risk(25) == "MEDIUM"
    assert config.classify_risk(49) == "MEDIUM"
    assert config.classify_risk(50) == "HIGH"
    assert config.classify_risk(74) == "HIGH"
    assert config.classify_risk(75) == "CRITICAL"
    assert config.classify_risk(100) == "CRITICAL"


# ---- Fusion: all three signals ------------------------------------------------
# fusion.fuse() now applies the logistic-regression model calibrated by
# training/calibrate_fusion.py (backend/models/fusion_calibration.json) rather
# than a hand-derived linear weight blend, so these tests check invariants of
# that model instead of a fixed formula.
def test_fusion_all_signals():
    r = fusion.fuse(91.0, 78.0, 62.0)
    assert 0.0 <= r["final_score"] <= 100.0
    assert r["signals_used"] == ["visual", "fft", "provenance"]
    assert r["risk_tier"] in ("HIGH", "CRITICAL")  # high visual score -> high risk


def test_fusion_monotonic_in_visual_score():
    low = fusion.fuse(10.0, 50.0, 50.0)
    high = fusion.fuse(90.0, 50.0, 50.0)
    assert high["final_score"] > low["final_score"]


# ---- Fusion: partial signals (missing signal imputed at calibration mean) ----
def test_fusion_two_signals():
    r = fusion.fuse(None, 80.0, 40.0)  # visual missing
    assert r["signals_used"] == ["fft", "provenance"]
    assert 0.0 <= r["final_score"] <= 100.0


def test_fusion_no_signals():
    r = fusion.fuse(None, None, None)
    assert r["final_score"] == 0.0
    assert r["signals_used"] == []


# ---- SHA-256 -----------------------------------------------------------------
def test_sha256(tmp_path):
    from lucent.pipeline import compute_sha256
    import hashlib

    p = tmp_path / "x.bin"
    p.write_bytes(b"lucent-ai-forensics")
    assert compute_sha256(str(p)) == hashlib.sha256(b"lucent-ai-forensics").hexdigest()


# ---- Provenance --------------------------------------------------------------
def test_provenance_suspicious_filename():
    from lucent import provenance

    res = provenance.analyze(
        "/tmp/x", "deepfake_swap_output.mp4", "abc" * 20, 1024 * 500, "video/mp4",
        {"width": 512, "height": 512, "fps": 25, "codec": "h264", "duration_seconds": 5},
    )
    assert res["score"] > 50
    assert res["sha256"] == "abc" * 20
