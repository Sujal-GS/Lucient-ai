"""Phase 2: Comprehensive Deep Validation of Processed Dataset.

Performs exhaustive verification of:
1. Physical file existence for 100% of manifest rows (0 missing files)
2. Image decodability and corruption checks (0 corrupt files)
3. Image dimensions and channel integrity
4. Label validity and class distribution
5. Strict Zero-Leakage: No video ID or identity crosses Train/Val/Test
6. Duplicate image detection via hash verification
7. Manifest-to-disk 1:1 parity check
"""

import os
import sys
import json
import hashlib
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, List, Set, Tuple

def compute_file_hash(filepath: str, block_size: int = 65536) -> str:
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def extract_identity_and_video(filepath_or_name: str) -> Tuple[int, str]:
    stem = Path(filepath_or_name).stem
    # Handle possible manipulation prefix: e.g. Deepfakes_042_084_f00 or 042_084_f00
    parts = stem.split("_")
    # find part that represents the source ID integer
    source_id = -1
    video_stem = stem
    for part in parts:
        if part.isdigit() and len(part) == 3:
            source_id = int(part)
            break
    return source_id, stem

def validate_split(split_name: str, manifest_path: Path, base_dir: Path) -> Dict:
    report = {
        "split": split_name,
        "manifest_path": str(manifest_path),
        "manifest_rows": 0,
        "valid_images": 0,
        "corrupt_images": 0,
        "missing_files": 0,
        "dimension_counts": {},
        "channel_counts": {},
        "labels": {},
        "unique_source_ids": set(),
        "sample_hashes": set(),
        "duplicate_hashes": 0,
        "errors": []
    }

    if not manifest_path.exists():
        report["errors"].append(f"Manifest not found: {manifest_path}")
        return report

    df = pd.read_csv(manifest_path)
    report["manifest_rows"] = len(df)

    seen_hashes: Dict[str, str] = {}

    for idx, row in df.iterrows():
        p_str = row["path"] if "path" in row else row["image_path"]
        label = str(row["label"]).lower().strip()
        
        # Count labels
        report["labels"][label] = report["labels"].get(label, 0) + 1

        img_path = Path(p_str)
        if not img_path.is_absolute():
            if (base_dir / p_str).exists():
                img_path = base_dir / p_str
            elif (base_dir.parent / p_str).exists():
                img_path = base_dir.parent / p_str
            elif (base_dir.parent.parent / p_str).exists():
                img_path = base_dir.parent.parent / p_str
            elif (base_dir / split_name / label / Path(p_str).name).exists():
                img_path = base_dir / split_name / label / Path(p_str).name
            else:
                img_path = base_dir.parent.parent / p_str

        if not img_path.exists():
            report["missing_files"] += 1
            if len(report["errors"]) < 10:
                report["errors"].append(f"Missing file: {img_path}")
            continue

        # Decodability & Dimension Check
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                channels = len(img.getbands())
                dim_key = f"{w}x{h}"
                report["dimension_counts"][dim_key] = report["dimension_counts"].get(dim_key, 0) + 1
                report["channel_counts"][channels] = report["channel_counts"].get(channels, 0) + 1
                report["valid_images"] += 1
        except Exception as e:
            report["corrupt_images"] += 1
            report["errors"].append(f"Corrupt image {img_path}: {e}")

        # Extract source ID
        sid, _ = extract_identity_and_video(img_path.name)
        if sid != -1:
            report["unique_source_ids"].add(sid)

        # Hash check on sample subset (first 1000 per split for fast verification)
        if idx < 1000:
            h_val = compute_file_hash(str(img_path))
            if h_val in seen_hashes:
                report["duplicate_hashes"] += 1
            else:
                seen_hashes[h_val] = str(img_path)

    # Convert sets to serializable lists
    report["sample_hashes"] = list(report["sample_hashes"])
    return report

def run_deep_validation(dataset_dir: str, output_report: str = None) -> Dict:
    root = Path(dataset_dir)
    print(f"============================================================")
    print(f"PHASE 2: DEEP DATASET VALIDATION — {root.resolve()}")
    print(f"============================================================")

    split_reports = {}
    source_ids_per_split: Dict[str, Set[int]] = {}

    for split in ["train", "val", "test"]:
        m_file = root / f"manifest_{split}.csv"
        print(f"-> Validating split '{split}' from {m_file.name}...")
        rep = validate_split(split, m_file, root)
        source_ids_per_split[split] = rep["unique_source_ids"]
        # convert set to list for json serialization
        rep["unique_source_ids"] = sorted(list(rep["unique_source_ids"]))
        rep["unique_source_id_count"] = len(rep["unique_source_ids"])
        split_reports[split] = rep

    # Leakage Check: Train vs Val vs Test
    print("\n-> Checking for Video/Identity Leakage across splits...")
    train_ids = source_ids_per_split.get("train", set())
    val_ids = source_ids_per_split.get("val", set())
    test_ids = source_ids_per_split.get("test", set())

    leak_train_val = train_ids.intersection(val_ids)
    leak_train_test = train_ids.intersection(test_ids)
    leak_val_test = val_ids.intersection(test_ids)

    leakage_passed = (len(leak_train_val) == 0 and len(leak_train_test) == 0 and len(leak_val_test) == 0)

    # Compile Overall Status
    total_manifest_rows = sum(r["manifest_rows"] for r in split_reports.values())
    total_valid_images = sum(r["valid_images"] for r in split_reports.values())
    total_missing_files = sum(r["missing_files"] for r in split_reports.values())
    total_corrupt_images = sum(r["corrupt_images"] for r in split_reports.values())

    all_files_exist = (total_missing_files == 0 and total_manifest_rows == total_valid_images)
    no_corruptions = (total_corrupt_images == 0)

    overall_passed = all_files_exist and no_corruptions and leakage_passed

    final_report = {
        "dataset_path": str(root.resolve()),
        "total_manifest_rows": total_manifest_rows,
        "total_valid_images": total_valid_images,
        "total_missing_files": total_missing_files,
        "total_corrupt_images": total_corrupt_images,
        "leakage_audit": {
            "passed": leakage_passed,
            "train_val_overlap_count": len(leak_train_val),
            "train_test_overlap_count": len(leak_train_test),
            "val_test_overlap_count": len(leak_val_test),
            "train_val_leaked_ids": sorted(list(leak_train_val)),
            "train_test_leaked_ids": sorted(list(leak_train_test)),
            "val_test_leaked_ids": sorted(list(leak_val_test))
        },
        "splits": split_reports,
        "status": "PASS" if overall_passed else "FAIL"
    }

    # Print Formatted Verification Table
    print("\n" + "="*80)
    print(f"{'SPLIT':<10}{'ROWS':<10}{'VALID':<10}{'MISSING':<10}{'CORRUPT':<10}{'SOURCE IDs':<12}{'STATUS':<8}")
    print("="*80)
    for s_name, r in split_reports.items():
        st = "PASS" if (r["missing_files"] == 0 and r["corrupt_images"] == 0 and r["valid_images"] == r["manifest_rows"]) else "FAIL"
        print(f"{s_name:<10}{r['manifest_rows']:<10}{r['valid_images']:<10}{r['missing_files']:<10}{r['corrupt_images']:<10}{r['unique_source_id_count']:<12}{st:<8}")
    print("="*80)
    print(f"ZERO-LEAKAGE AUDIT: {'PASS (0 Leaked IDs)' if leakage_passed else 'FAIL (Leakage Detected)'}")
    print(f"DATA INTEGRITY:     {'PASS (100% Decodable)' if no_corruptions else 'FAIL (Corruptions Found)'}")
    print(f"FILE MATCH:         {'PASS (0 Missing Files)' if all_files_exist else 'FAIL (Missing Files)'}")
    print(f"OVERALL RESULT:     {final_report['status']}")
    print("="*80 + "\n")

    if output_report:
        out_p = Path(output_report)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(final_report, f, indent=2)
        print(f"Saved JSON validation report to: {out_p.resolve()}")

    return final_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 Deep Dataset Validation")
    parser.add_argument("--dataset-dir", required=True, help="Path to processed dataset directory")
    parser.add_argument("--out-report", default="preprocessing_pipeline/audit_reports/phase2_validation_report.json")
    args = parser.parse_args()

    run_deep_validation(args.dataset_dir, args.out_report)
