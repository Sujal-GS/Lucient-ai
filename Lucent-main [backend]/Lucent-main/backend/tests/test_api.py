"""Integration tests for Lucent.AI HTTP API.

Uses REACT_APP_BACKEND_URL (from /app/frontend/.env) so we hit the same
external URL the browser would.
"""
import io
import os
import re
import tempfile

import numpy as np
import pytest
import requests

# Load frontend .env to pick REACT_APP_BACKEND_URL
_FRONT_ENV = "/app/frontend/.env"
if os.path.exists(_FRONT_ENV):
    with open(_FRONT_ENV) as f:
        for line in f:
            if line.startswith("REACT_APP_BACKEND_URL="):
                os.environ["REACT_APP_BACKEND_URL"] = line.split("=", 1)[1].strip()
                break

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


# ---------- helpers -----------------------------------------------------------
def _make_real_mp4(duration_frames: int = 30, size: int = 128) -> bytes:
    """Generate a real (decodable) short mp4 using OpenCV VideoWriter."""
    import cv2

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.close()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp.name, fourcc, 15.0, (size, size))
    rng = np.random.default_rng(42)
    for _ in range(duration_frames):
        frame = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    with open(tmp.name, "rb") as f:
        data = f.read()
    os.unlink(tmp.name)
    assert len(data) > 0
    return data


@pytest.fixture(scope="session")
def real_mp4_bytes():
    return _make_real_mp4()


@pytest.fixture(scope="session")
def analyzed_case(real_mp4_bytes):
    files = {"file": ("clip.mp4", real_mp4_bytes, "video/mp4")}
    r = requests.post(f"{BASE_URL}/api/analyze", files=files, timeout=120)
    assert r.status_code == 200, r.text
    return r.json()


# ---------- Health ------------------------------------------------------------
def test_health():
    r = requests.get(f"{BASE_URL}/api/health", timeout=15)
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "healthy"
    assert d["database"] == "connected"
    assert d["model_available"] is True
    assert d["mock_mode"] is False


# ---------- Analyze: real video (3 signals) -----------------------------------
def test_analyze_real_video(analyzed_case, real_mp4_bytes):
    import hashlib

    d = analyzed_case
    assert re.match(r"^LUC-2026-[A-Z0-9]{6}$", d["case_id"]), d["case_id"]
    sha = d["file"]["sha256"]
    assert re.match(r"^[0-9a-f]{64}$", sha)
    assert sha == hashlib.sha256(real_mp4_bytes).hexdigest()

    scores = d["scores"]
    for k in ("visual", "fft", "provenance", "final"):
        assert k in scores
    assert d["risk"]["tier"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL", "INCONCLUSIVE")
    assert isinstance(d["risk"]["label"], str)
    assert isinstance(d["evidence"], list) and len(d["evidence"]) >= 3
    assert d["analysis"]["signals_used"] == 3
    assert set(d["analysis"]["signals"]) == {"visual", "fft", "provenance"}

    # Fusion consistency check
    from lucent import fusion as fusion_module
    fused_expected = fusion_module.fuse(scores["visual"], scores["fft"], scores["provenance"])
    assert abs(scores["final"] - fused_expected["final_score"]) < 0.01


# ---------- Analyze: fake mp4 bytes -> graceful fallback ----------------------
def test_analyze_fake_mp4_graceful():
    files = {"file": ("garbage.mp4", b"NOT-A-REAL-VIDEO-BYTES" * 50, "video/mp4")}
    r = requests.post(f"{BASE_URL}/api/analyze", files=files, timeout=60)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["scores"]["visual"] is None
    assert d["scores"]["fft"] is None
    assert d["scores"]["provenance"] is not None
    assert d["analysis"]["signals"] == ["provenance"]
    assert d["analysis"]["signals_used"] == 1


# ---------- Validation --------------------------------------------------------
def test_analyze_unsupported_extension():
    files = {"file": ("note.txt", b"hello world", "text/plain")}
    r = requests.post(f"{BASE_URL}/api/analyze", files=files, timeout=15)
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_analyze_empty_file():
    files = {"file": ("empty.mp4", b"", "video/mp4")}
    r = requests.post(f"{BASE_URL}/api/analyze", files=files, timeout=15)
    assert r.status_code == 400


# ---------- Retrieve stored analysis ------------------------------------------
def test_get_analysis(analyzed_case):
    cid = analyzed_case["case_id"]
    r = requests.get(f"{BASE_URL}/api/analysis/{cid}", timeout=15)
    assert r.status_code == 200
    d = r.json()
    assert d["case_id"] == cid
    assert d["file"]["sha256"] == analyzed_case["file"]["sha256"]


def test_get_analysis_not_found():
    r = requests.get(f"{BASE_URL}/api/analysis/LUC-2026-NOPEEE", timeout=15)
    assert r.status_code == 404
    assert "detail" in r.json()


# ---------- PDF report --------------------------------------------------------
def test_get_report_pdf(analyzed_case):
    cid = analyzed_case["case_id"]
    r = requests.get(f"{BASE_URL}/api/analysis/{cid}/report", timeout=30)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/pdf")
    assert r.content[:4] == b"%PDF"
