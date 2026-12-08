"""Dataset integrity verification for the processed FaceForensics++ output.

Run against either the OLD (corrupted) or NEW (corrected) processed_ffpp
directory to produce a report of:
  - manifest rows vs physical files (collision symptom)
  - unique source ids / source-pair ids
  - manipulation-type distribution per split
  - duplicate manifest paths
  - missing files referenced by the manifest
  - unexpected files present on disk but not in any manifest

Used both to document why the old dataset was invalid (Section 3 of the
dataset-correction task) and to confirm the corrected dataset before training.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd


def _manip_from_all_manifest(all_manifest_path: Path):
    if not all_manifest_path.exists():
        return None
    return pd.read_csv(all_manifest_path)


def verify(processed_dir: str) -> dict:
    root = Path(processed_dir)
    report = {"processed_dir": str(root), "splits": {}}

    all_manifest = _manip_from_all_manifest(root / "all_manifest.csv")

    for split in ("train", "val", "test"):
        manifest_path = root / f"manifest_{split}.csv"
        split_report = {}
        if not manifest_path.exists():
            split_report["error"] = "manifest not found"
            report["splits"][split] = split_report
            continue

        df = pd.read_csv(manifest_path)
        df = df[df["label"].notna()]

        n_real_rows = int((df["label"] == "real").sum())
        n_fake_rows = int((df["label"] == "fake").sum())

        real_dir = root / split / "real"
        fake_dir = root / split / "fake"
        real_files = set(str(p.resolve()) for p in real_dir.glob("*.jpg")) if real_dir.exists() else set()
        fake_files = set(str(p.resolve()) for p in fake_dir.glob("*.jpg")) if fake_dir.exists() else set()

        manifest_paths = set(str(Path(p).resolve()) for p in df["path"].astype(str))
        duplicate_paths = int(df["path"].duplicated().sum())
        missing_files = sorted(p for p in manifest_paths if not os.path.exists(p))
        unexpected_files = sorted((real_files | fake_files) - manifest_paths)

        split_report.update({
            "manifest_real_rows": n_real_rows,
            "manifest_fake_rows": n_fake_rows,
            "physical_real_files": len(real_files),
            "physical_fake_files": len(fake_files),
            "duplicate_manifest_paths": duplicate_paths,
            "missing_files_referenced_by_manifest": len(missing_files),
            "missing_files_sample": missing_files[:5],
            "unexpected_files_on_disk": len(unexpected_files),
            "row_to_file_ratio_fake": round(n_fake_rows / len(fake_files), 3) if fake_files else None,
            "row_to_file_ratio_real": round(n_real_rows / len(real_files), 3) if real_files else None,
        })

        if all_manifest is not None and "manipulation" in all_manifest.columns:
            sub = all_manifest[all_manifest["split"] == split]
            manip_counts = sub.groupby("manipulation")["image_path"].nunique().to_dict()
            manip_row_counts = sub.groupby("manipulation").size().to_dict()
            split_report["manipulation_unique_files"] = manip_counts
            split_report["manipulation_manifest_rows"] = manip_row_counts
            split_report["manipulation_types_present"] = sorted(manip_counts.keys())

            source_ids = sub["source_id"].nunique()
            split_report["unique_source_ids"] = int(source_ids)

        report["splits"][split] = split_report

    # Identity-safety: confirm no source id appears in more than one split.
    if all_manifest is not None:
        by_split = all_manifest.groupby("source_id")["split"].nunique()
        leaking = by_split[by_split > 1]
        report["identity_leakage_source_ids"] = leaking.index.tolist()

    return report


def print_report(report: dict):
    print(f"\n=== Dataset integrity report: {report['processed_dir']} ===")
    for split, r in report["splits"].items():
        if "error" in r:
            print(f"[{split}] ERROR: {r['error']}")
            continue
        print(f"\n[{split}]")
        print(f"  manifest rows:   real={r['manifest_real_rows']:>6}  fake={r['manifest_fake_rows']:>6}")
        print(f"  physical files:  real={r['physical_real_files']:>6}  fake={r['physical_fake_files']:>6}")
        print(f"  row/file ratio:  real={r['row_to_file_ratio_real']}  fake={r['row_to_file_ratio_fake']}  (expect ~1.0)")
        print(f"  duplicate manifest paths: {r['duplicate_manifest_paths']}")
        print(f"  missing files referenced by manifest: {r['missing_files_referenced_by_manifest']}")
        print(f"  unexpected files on disk (not in manifest): {r['unexpected_files_on_disk']}")
        if "manipulation_unique_files" in r:
            print(f"  unique source ids: {r.get('unique_source_ids')}")
            print(f"  manipulation types present: {r['manipulation_types_present']}")
            print(f"  unique files per manipulation: {r['manipulation_unique_files']}")
    if report.get("identity_leakage_source_ids"):
        print(f"\n!! IDENTITY LEAKAGE across splits for source ids: {report['identity_leakage_source_ids']}")
    else:
        print("\nIdentity split check: OK (no source id appears in more than one split)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    rep = verify(args.processed_dir)
    print_report(rep)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(rep, f, indent=2, default=str)
        print(f"\nWrote {args.out_json}")
