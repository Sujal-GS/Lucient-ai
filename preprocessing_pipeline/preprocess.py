"""Phase 3E: Master Dataset Preprocessing Pipeline & Orchestrator CLI.

Connects Frame Extraction -> Face Detection -> Primary Face Selection ->
Square Cropping -> 224x224 RGB Normalization -> Manifest Generation -> Deep Validation.
"""

import os
import sys
import time
import json
import hashlib
import logging
import argparse
from pathlib import Path

# Ensure root workspace is in sys.path for direct script invocation
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
from tqdm import tqdm

from preprocessing_pipeline.config import PreprocessingConfig
from preprocessing_pipeline.extract_frames import extract_frames_from_video
from preprocessing_pipeline.detect_faces import FaceDetector, FrameDetectionResult
from preprocessing_pipeline.crop_faces import FaceCropper, CroppedFaceResult
from preprocessing_pipeline.build_manifest import ManifestBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("preprocessing_pipeline.preprocess")


class PreprocessingPipeline:
    """Master pipeline orchestrator for end-to-end dataset generation."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.output_dir = Path(self.config.output_dir)
        self.detector = FaceDetector(self.config)
        self.cropper = FaceCropper(self.config)
        self.manifest_builder = ManifestBuilder(self.output_dir)

    def discover_raw_videos(self) -> List[Dict[str, Any]]:
        """Scans dataset root and catalogs all original and manipulated video files."""
        root = self.config.dataset_root
        if not root.exists():
            raise FileNotFoundError(f"Raw dataset root directory not found: {root}")

        video_catalog = []

        # 1. Original / Real Sequences
        orig_dir = root / "original"
        if orig_dir.exists():
            for v_path in sorted(orig_dir.glob("*.mp4")):
                stem = v_path.stem
                try:
                    source_id = int(stem.split("_")[0]) if "_" in stem else int(stem)
                except ValueError:
                    source_id = 0
                split = self.config.get_split_for_source_id(source_id)
                video_catalog.append({
                    "video_path": v_path,
                    "video_id": stem,
                    "source_id": source_id,
                    "identity_id": source_id,
                    "manipulation": "original",
                    "label": 0,
                    "split": split
                })

        # 2. Manipulated / Synthetic Sequences
        for manip in self.config.manipulation_types:
            manip_dir = root / manip
            if not manip_dir.exists():
                continue
            for v_path in sorted(manip_dir.glob("*.mp4")):
                stem = v_path.stem
                try:
                    source_id = int(stem.split("_")[0]) if "_" in stem else int(stem)
                except ValueError:
                    source_id = 0
                split = self.config.get_split_for_source_id(source_id)
                video_catalog.append({
                    "video_path": v_path,
                    "video_id": stem,
                    "source_id": source_id,
                    "identity_id": source_id,
                    "manipulation": manip,
                    "label": 1,
                    "split": split
                })

        logger.info("Discovered %d total videos across %s", len(video_catalog), root)
        return video_catalog

    def process_single_video(
        self,
        video_info: Dict[str, Any],
        resume: bool = True
    ) -> Dict[str, Any]:
        """Runs end-to-end preprocessing on one video sequence."""
        v_path = video_info["video_path"]
        manip = video_info["manipulation"]
        stem = video_info["video_id"]
        source_id = video_info["source_id"]
        label = video_info["label"]
        split = video_info["split"]
        source_video_tag = f"{manip}_{stem}"

        sub_label_dir = "real" if label == 0 else "fake"
        target_dir = self.output_dir / split / sub_label_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        video_stats = {
            "video": source_video_tag,
            "frames_extracted": 0,
            "faces_detected": 0,
            "no_face_frames": 0,
            "crops_saved": 0,
            "skipped_existing": 0,
            "errors": []
        }

        # Step 1: Deterministic Frame Extraction
        extracted_frames, vid_meta = extract_frames_from_video(
            video_path=v_path,
            num_frames=self.config.frames_per_video,
            strategy=self.config.sampling_strategy
        )

        if not vid_meta.get("is_readable", False) or len(extracted_frames) == 0:
            video_stats["errors"].append(f"Unreadable or empty video: {v_path}")
            return video_stats

        video_stats["frames_extracted"] = len(extracted_frames)

        for frame_index, frame_bgr in extracted_frames:
            filename = f"{manip}_{stem}_frame_{frame_index:03d}.jpg"
            output_image_path = target_dir / filename
            rel_image_path = f"{split}/{sub_label_dir}/{filename}"

            # Step 2: Resume check
            if resume and output_image_path.exists() and output_image_path.stat().st_size > 0:
                video_stats["skipped_existing"] += 1
                if rel_image_path not in self.manifest_builder._seen_paths:
                    self.manifest_builder.add_record(
                        image_path=rel_image_path,
                        label=label,
                        video_id=stem,
                        frame_number=frame_index,
                        identity_id=source_id,
                        manipulation=manip,
                        split=split,
                        source_video=source_video_tag,
                        detector_confidence=1.0,
                        num_faces_detected=1,
                        crop_bbox=[]
                    )
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_meta = {
                "source_video": source_video_tag,
                "video_id": stem,
                "source_id": source_id,
                "identity_id": source_id,
                "manipulation": manip,
                "label": label,
                "split": split,
                "frame_index": frame_index
            }

            # Step 3: Face Detection & Primary Selection
            det_res = self.detector.detect_faces(frame_rgb, metadata=frame_meta)
            if not det_res.success:
                video_stats["no_face_frames"] += 1
                continue

            video_stats["faces_detected"] += det_res.num_faces_detected

            # Step 4: Square Crop & 224x224 RGB Formatting
            crop_res = self.cropper.crop_and_normalize(frame_rgb, det_res, is_bgr=False)
            if not crop_res.success:
                video_stats["errors"].append(f"Crop failed on frame {frame_index}: {crop_res.error_message}")
                continue

            # Step 5: Collision-Safe Disk Write
            if output_image_path.exists() and not resume:
                raise FileExistsError(f"Collision detected! Output file already exists: {output_image_path}")

            # Convert RGB back to BGR for OpenCV JPEG serialization
            crop_bgr = cv2.cvtColor(crop_res.image_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(
                str(output_image_path),
                crop_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, self.config.output_quality]
            )

            # Step 6: Add to Manifest
            self.manifest_builder.add_record(
                image_path=rel_image_path,
                label=label,
                video_id=stem,
                frame_number=frame_index,
                identity_id=source_id,
                manipulation=manip,
                split=split,
                source_video=source_video_tag,
                detector_confidence=crop_res.detector_confidence or 1.0,
                num_faces_detected=det_res.num_faces_detected,
                crop_bbox=list(crop_res.final_crop_bbox) if crop_res.final_crop_bbox else []
            )
            video_stats["crops_saved"] += 1

        return video_stats

    def run_pipeline(
        self,
        sample_count: Optional[int] = None,
        resume: bool = True
    ) -> Dict[str, Any]:
        """Executes full pipeline orchestration across discovered videos."""
        start_time = time.time()
        catalog = self.discover_raw_videos()

        if sample_count is not None and sample_count > 0:
            # Select balanced subset across categories
            cats = {}
            for item in catalog:
                cats.setdefault(item["manipulation"], []).append(item)
            
            selected = []
            per_cat = max(1, sample_count // max(1, len(cats)))
            for manip, items in cats.items():
                selected.extend(items[:per_cat])
            catalog = selected[:sample_count]
            logger.info("Sample Mode: Running on %d balanced sample videos", len(catalog))

        total_extracted = 0
        total_faces = 0
        total_no_face = 0
        total_crops = 0
        video_summaries = []

        for v_info in tqdm(catalog, desc="Processing Videos"):
            v_stat = self.process_single_video(v_info, resume=resume)
            total_extracted += v_stat["frames_extracted"]
            total_faces += v_stat["faces_detected"]
            total_no_face += v_stat["no_face_frames"]
            total_crops += v_stat["crops_saved"]
            video_summaries.append(v_stat)

        # Validate Split Integrity
        is_leak_free, leak_errors = self.manifest_builder.validate_split_integrity()
        if not is_leak_free:
            logger.error("SPLIT INTEGRITY CHECK FAILED:\n%s", "\n".join(leak_errors))
            raise RuntimeError(f"Split integrity verification failed: {leak_errors}")

        # Save Manifests
        saved_manifests = self.manifest_builder.save_manifests()
        summary_stats = self.manifest_builder.get_summary_statistics()

        # Run Deep Image Physical Validation
        validation_report = self.validate_generated_dataset()

        elapsed = time.time() - start_time
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": round(elapsed, 2),
            "videos_processed": len(catalog),
            "frames_extracted": total_extracted,
            "faces_detected": total_faces,
            "no_face_frames": total_no_face,
            "successful_crops": total_crops,
            "manifest_rows": len(self.manifest_builder.records),
            "saved_manifests": {k: str(v) for k, v in saved_manifests.items()},
            "summary_statistics": summary_stats,
            "validation_report": validation_report
        }

        # Save machine-readable JSON report
        report_path = self.output_dir / "pipeline_run_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Saved pipeline run report -> %s", report_path)

        return report

    def validate_generated_dataset(self) -> Dict[str, Any]:
        """Deep physical verification of all generated crops and manifest paths."""
        records = self.manifest_builder.records
        if not records:
            return {"status": "SKIPPED", "reason": "No crops in manifest."}

        errors = []
        hashes = set()
        duplicate_hashes = 0
        shape_failures = 0
        corrupt_images = 0

        for r in records:
            img_rel_path = r["image_path"]
            img_abs_path = self.output_dir / img_rel_path

            if not img_abs_path.exists():
                errors.append(f"Missing file: {img_rel_path}")
                continue

            try:
                img = cv2.imread(str(img_abs_path))
                if img is None or img.size == 0:
                    corrupt_images += 1
                    errors.append(f"Corrupt or unreadable image: {img_rel_path}")
                    continue

                if img.shape != (224, 224, 3):
                    shape_failures += 1
                    errors.append(f"Invalid shape {img.shape} for: {img_rel_path}")

                # Compute file hash
                with open(img_abs_path, "rb") as f:
                    fhash = hashlib.sha256(f.read()).hexdigest()
                if fhash in hashes:
                    duplicate_hashes += 1
                else:
                    hashes.add(fhash)

            except Exception as e:
                errors.append(f"Read error on {img_rel_path}: {e}")

        is_passed = len(errors) == 0
        return {
            "status": "PASSED" if is_passed else "FAILED",
            "total_files_checked": len(records),
            "shape_failures": shape_failures,
            "corrupt_images": corrupt_images,
            "duplicate_hashes": duplicate_hashes,
            "error_count": len(errors),
            "errors": errors[:10]
        }


def main():
    parser = argparse.ArgumentParser(description="Master Preprocessing Pipeline CLI")
    parser.add_argument("--sample-videos", type=int, default=None, help="Process small sample of N videos")
    parser.add_argument("--full", action="store_true", help="Process all available videos in dataset")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom output directory")
    parser.add_argument("--detector-type", type=str, default="auto", choices=["auto", "mtcnn", "haar"])
    parser.add_argument("--confidence-threshold", type=float, default=0.90)
    parser.add_argument("--no-resume", action="store_true", help="Do not skip existing output files")
    args = parser.parse_args()

    cfg = PreprocessingConfig(
        detector_type=args.detector_type,
        min_face_confidence=args.confidence_threshold
    )
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)

    pipeline = PreprocessingPipeline(cfg)

    sample_n = args.sample_videos if args.sample_videos else (12 if not args.full else None)
    logger.info("Starting Master Preprocessing Pipeline...")
    report = pipeline.run_pipeline(sample_count=sample_n, resume=not args.no_resume)

    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Videos Processed:    {report['videos_processed']}")
    print(f"Frames Extracted:    {report['frames_extracted']}")
    print(f"Faces Detected:      {report['faces_detected']}")
    print(f"No-Face Frames:      {report['no_face_frames']}")
    print(f"Successful Crops:    {report['successful_crops']}")
    print(f"Manifest Rows:       {report['manifest_rows']}")
    print(f"Validation Status:   {report['validation_report']['status']}")
    print(f"Elapsed Time:        {report['elapsed_seconds']}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
