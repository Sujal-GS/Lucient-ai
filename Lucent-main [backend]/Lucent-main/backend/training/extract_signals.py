"""Extract raw per-signal scores (Visual, FFT, Provenance) for every sample in a
manifest CSV, without any fusion. This is the shared diagnostic/calibration
input: run once per manifest, cache to CSV, and everything downstream
(distributions, independent-signal metrics, LR calibration, ablation) reads
from the cache instead of re-running expensive model inference.

Visual inference is batched directly against DeepfakeClassifier.predict_batch
for throughput; FFT and Provenance are computed per-sample (cheap, CPU-only).
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lucent import config, deepfake_model, fft_analysis, frames as frames_mod, media, provenance  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("extract_signals")


def _label_to_int(label: str) -> int:
    s = str(label).strip().lower()
    if s in ("1", "fake", "manipulated", "synthetic", "deepfake"):
        return 1
    if s in ("0", "real", "authentic", "pristine"):
        return 0
    raise ValueError(f"Unrecognised label '{label}'")


def _load_video_path_lookup(manifest_csv: str) -> dict:
    """Map crop image path -> original source video path, via the sibling
    all_manifest.csv written by preprocess_ffpp.py. Provenance must analyze
    the ORIGINAL media (see lucent/provenance.py module docstring and the
    product architecture note in training/preprocess_ffpp.py), not the
    internal crop filename -- the crop filename now embeds the manipulation
    type for collision-safety (e.g. 'Deepfakes__000_003_f00.jpg'), and some
    manipulation names collide with provenance's suspicious-filename-token
    heuristic ('Deepfakes' contains 'deepfake', 'FaceSwap' contains 'swap'),
    which would leak the ground-truth label into the provenance score instead
    of measuring genuine provenance signal.
    """
    all_manifest_path = Path(manifest_csv).parent / "all_manifest.csv"
    if not all_manifest_path.exists():
        logger.warning("No all_manifest.csv found next to %s; provenance will fall back to "
                        "analyzing the crop file directly (may leak manipulation-type filename tokens).",
                        manifest_csv)
        return {}
    all_df = pd.read_csv(all_manifest_path)
    # Keys are normalized to absolute paths since callers may pass either
    # relative (as written by preprocess_ffpp.py) or absolute (e.g. a balanced
    # subset manifest built with os.path.abspath) crop paths -- a mismatch
    # here silently falls through to the crop-file fallback and reintroduces
    # the filename-token leakage this lookup exists to prevent.
    return {
        str(Path(p).resolve()): v
        for p, v in zip(all_df["image_path"].astype(str), all_df["video_path"].astype(str))
    }


def extract(manifest_csv: str, limit: int = None, batch_size: int = 32) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    df = df[df["label"].notna()]
    if limit:
        reals = df[df["label"].isin(["real", "0"])].head(limit // 2)
        fakes = df[df["label"].isin(["fake", "1"])].head(limit // 2)
        df = pd.concat([reals, fakes]).reset_index(drop=True)

    video_path_lookup = _load_video_path_lookup(manifest_csv)
    video_meta_cache = {}

    clf = deepfake_model.get_model(config.VISUAL_MODEL_ID)
    if clf is None:
        raise RuntimeError(f"Visual model '{config.VISUAL_MODEL_ID}' failed to load.")
    logger.info("Visual model loaded: %s (device=%s)", clf.model_id, clf._device)

    n = len(df)
    logger.info("Extracting signals for %d samples from %s", n, manifest_csv)

    paths, y_true, imgs = [], [], []
    for _, row in df.iterrows():
        path = row["path"] if "path" in row else row["image_path"]
        paths.append(path)
        y_true.append(_label_to_int(row["label"]))

    fft_scores = np.full(n, np.nan)
    prov_scores = np.full(n, np.nan)
    visual_scores = np.full(n, np.nan)
    faces_found_flags = np.zeros(n, dtype=bool)

    start = time.time()
    batch_imgs, batch_idx = [], []

    def flush_visual_batch():
        if not batch_imgs:
            return
        probs = clf.predict_batch(batch_imgs)
        for j, p in zip(batch_idx, probs):
            visual_scores[j] = p * 100.0
        batch_imgs.clear()
        batch_idx.clear()

    for i, path in enumerate(paths):
        try:
            frames, tech_meta = media.load_samples(path, config.FRAME_SAMPLE_COUNT)
        except Exception as exc:
            logger.warning("load failed for %s: %s", path, exc)
            continue
        img = frames[0]

        try:
            fft_res = fft_analysis.analyze(frames)
            fft_scores[i] = fft_res["score"]
        except Exception as exc:
            logger.warning("FFT failed for %s: %s", path, exc)

        try:
            video_path = video_path_lookup.get(str(Path(path).resolve()))
            if video_path and Path(video_path).exists():
                if video_path not in video_meta_cache:
                    video_meta_cache[video_path] = frames_mod.probe_video(video_path)
                video_tech_meta = dict(video_meta_cache[video_path])
                video_tech_meta["media_kind"] = "video"
                video_tech_meta["has_exif"] = False
                prov_res = provenance.analyze(
                    video_path, Path(video_path).name, "diag",
                    os.path.getsize(video_path), "video/mp4", video_tech_meta,
                )
            else:
                # Fall back to the crop itself only if the original video is
                # unavailable (e.g. a manifest with no all_manifest.csv sibling).
                prov_res = provenance.analyze(path, Path(path).name, "diag", os.path.getsize(path), "image/jpeg", tech_meta)
            prov_scores[i] = prov_res["score"]
        except Exception as exc:
            logger.warning("Provenance failed for %s: %s", path, exc)

        face = media.crop_primary_face(img) if config.FACE_CROP_FOR_MODEL else None
        faces_found_flags[i] = face is not None
        batch_imgs.append(face if face is not None else img)
        batch_idx.append(i)

        if len(batch_imgs) >= batch_size:
            flush_visual_batch()

        if (i + 1) % 500 == 0 or (i + 1) == n:
            elapsed = time.time() - start
            logger.info("Processed %d/%d (%.1fs elapsed, %.1f/s)", i + 1, n, elapsed, (i + 1) / max(elapsed, 1e-6))

    flush_visual_batch()

    out = pd.DataFrame({
        "path": paths,
        "y_true": y_true,
        "visual_score": visual_scores,
        "fft_score": fft_scores,
        "provenance_score": prov_scores,
        "face_found": faces_found_flags,
    })
    out = out.dropna(subset=["visual_score", "fft_score", "provenance_score"]).reset_index(drop=True)
    logger.info("Extraction complete: %d/%d usable rows", len(out), n)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df_out = extract(args.manifest, limit=args.limit)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)
    print(f"Wrote {len(df_out)} rows to {args.out}")
