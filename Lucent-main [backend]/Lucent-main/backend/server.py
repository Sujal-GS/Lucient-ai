import asyncio
import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorClient
from starlette.middleware.cors import CORSMiddleware

from lucent import config, deepfake_model, fusion, pipeline, report

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

app = FastAPI(title="Lucent.AI Forensics API", version=config.VERSION)
api_router = APIRouter(prefix="/api")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("lucent.api")


async def _generate_case_id() -> str:
    count = await db.cases.count_documents({})
    seq = count + 1
    for _ in range(5):
        candidate = f"LUC-2026-{seq:06d}"
        if await db.cases.find_one({"case_id": candidate}, {"_id": 1}) is None:
            return candidate
        seq += 1
    return f"LUC-2026-{uuid.uuid4().hex[:6].upper()}"


def _validate_upload(filename: str, content_type: str) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="No file was provided.")
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{ext}'. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}.",
        )
    if content_type and not content_type.startswith(config.SUPPORTED_MIME_PREFIXES):
        raise HTTPException(status_code=400, detail=f"Unsupported MIME type '{content_type}'. An image or video file is required.")
    return ext


@api_router.get("/")
async def root():
    return {"message": "Lucent.AI Forensics API", "version": config.VERSION}


@api_router.get("/health")
async def health():
    db_ok = True
    try:
        await db.command("ping")
    except Exception:
        db_ok = False
    model_ok = os.path.exists(config.HAARCASCADE_PATH)

    # Objective 2: prove exactly which checkpoint is resolved and loaded --
    # not an old checkpoint, not a HF fallback, not the corrupted-dataset one.
    clf = deepfake_model.get_model(config.VISUAL_MODEL_ID)
    model_info = {
        "configured_visual_model_id": config.VISUAL_MODEL_ID,
        "loaded": clf is not None,
        "resolved_checkpoint_path": getattr(clf, "checkpoint_path", None) if clf else None,
        "is_corrected_checkpoint": "xception_ffpp_corrected" in str(config.VISUAL_MODEL_ID),
        "is_old_corrupted_checkpoint": bool(
            "xception_ffpp" in str(config.VISUAL_MODEL_ID) and "xception_ffpp_corrected" not in str(config.VISUAL_MODEL_ID)
        ),
        "is_huggingface_fallback": not str(config.VISUAL_MODEL_ID).startswith(str(config.MODELS_DIR)),
        "input_size": getattr(clf, "input_size", None) if clf else None,
        "device": getattr(clf, "_device", None) if clf else None,
    }

    # Objective 4: confirm production fusion uses the persisted, frozen
    # calibration artifact (not manually reconstructed weights).
    calib_path = config.MODELS_DIR / "fusion_calibration.json"
    calib = fusion._load_calibration()
    fusion_info = {
        "calibration_artifact_path": str(calib_path),
        "calibration_artifact_exists": calib_path.exists(),
        "loaded_from_frozen_artifact": calib is not None,
        "feature_cols": calib.get("feature_cols") if calib else None,
        "scaler_mean": calib.get("scaler_mean") if calib else None,
        "scaler_scale": calib.get("scaler_scale") if calib else None,
        "coef": calib.get("coef") if calib else None,
        "intercept": calib.get("intercept") if calib else None,
        "threshold_0_100": calib.get("threshold_0_100") if calib else None,
        "relative_contribution": calib.get("relative_contribution") if calib else None,
    }

    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "connected" if db_ok else "unavailable",
        "model_available": model_ok,
        "dl_model_enabled": config.USE_DL_MODEL,
        "visual_model_id": config.VISUAL_MODEL_ID,
        "mock_mode": config.USE_MOCK_ANALYSIS,
        "version": config.VERSION,
        "model": model_info,
        "fusion": fusion_info,
        "min_face_coverage": config.MIN_FACE_COVERAGE,
    }


@api_router.post("/analyze")
async def analyze(file: UploadFile = File(...), debug: bool = Query(False)):
    ext = _validate_upload(file.filename, file.content_type or "")

    # Stream to a temp file with an enforced size limit.
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
    tmp_path = tmp.name
    total = 0
    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > config.MAX_FILE_SIZE_BYTES:
                tmp.close()
                os.unlink(tmp_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum allowed size of {config.MAX_FILE_SIZE_MB} MB.",
                )
            tmp.write(chunk)
        tmp.close()

        if total == 0:
            os.unlink(tmp_path)
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        case_id = await _generate_case_id()
        safe_name = os.path.basename(file.filename)

        # Persist the case before analysis.
        await db.cases.insert_one({
            "case_id": case_id,
            "filename": safe_name,
            "file_size": total,
            "status": "processing",
            "created_at": datetime.now(timezone.utc).isoformat(),
        })

        try:
            fallback_mime = f"image/{ext}" if ext in config.IMAGE_EXTENSIONS else f"video/{ext}"
            result = await asyncio.to_thread(
                pipeline.run_analysis, case_id, tmp_path, safe_name, file.content_type or fallback_mime, debug
            )
        except Exception as exc:
            logger.exception("Analysis pipeline failed for case=%s", case_id)
            await db.cases.update_one({"case_id": case_id}, {"$set": {"status": "failed"}})
            raise HTTPException(status_code=500, detail="Analysis failed while processing the video.") from exc

        result["created_at"] = datetime.now(timezone.utc).isoformat()

        await db.analysis_results.update_one(
            {"case_id": case_id}, {"$set": result}, upsert=True
        )
        await db.cases.update_one(
            {"case_id": case_id},
            {"$set": {
                "status": "completed",
                "file_hash": result["file"]["sha256"],
                "final_score": result["scores"]["final"],
                "risk_tier": result["risk"]["tier"],
            }},
        )
        return result
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@api_router.get("/analysis/{case_id}")
async def get_analysis(case_id: str):
    doc = await db.analysis_results.find_one({"case_id": case_id}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail=f"No analysis found for case '{case_id}'.")
    return doc


@api_router.get("/analysis/{case_id}/report")
async def get_report(case_id: str):
    doc = await db.analysis_results.find_one({"case_id": case_id}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail=f"No analysis found for case '{case_id}'.")
    pdf_bytes = report.generate_report(doc)
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={case_id}_lucent_report.pdf"},
    )


@api_router.get("/analysis/{case_id}/exif-report")
async def get_exif_report(case_id: str):
    doc = await db.analysis_results.find_one({"case_id": case_id}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail=f"No analysis found for case '{case_id}'.")
    pdf_bytes = report.generate_exif_report(doc)
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={case_id}_exif_report.pdf"},
    )


app.include_router(api_router)

origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
