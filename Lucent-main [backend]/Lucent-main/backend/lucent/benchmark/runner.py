"""Benchmark orchestration.

For every condition (clean + robustness perturbations) and every sample we obtain
P(fake) from both systems, then compute metrics per (system, condition). Returns a
results dict that the report module renders to HTML/PDF.
"""
import logging
import os
import shutil
import tempfile
import time
from typing import List, Optional

from .. import config
from . import metrics as metrics_mod
from . import perturb, predictors
from .dataset import Sample, load_dataset

logger = logging.getLogger("lucent.benchmark.runner")

SYSTEMS = ("lucent", "baseline")


def run_benchmark(
    source: str,
    conditions: Optional[List[str]] = None,
    limit: Optional[int] = None,
    threshold: Optional[float] = None,
) -> dict:
    conditions = conditions or perturb.CONDITIONS
    samples: List[Sample] = load_dataset(source)
    if limit:
        # keep class balance-ish by interleaving
        reals = [s for s in samples if s.label == 0][: max(1, limit // 2)]
        fakes = [s for s in samples if s.label == 1][: max(1, limit // 2)]
        samples = reals + fakes
    if not samples:
        raise ValueError(f"No labeled samples found under '{source}'.")

    n_real = sum(1 for s in samples if s.label == 0)
    n_fake = sum(1 for s in samples if s.label == 1)
    logger.info("Benchmark on %d samples (real=%d fake=%d) conditions=%s", len(samples), n_real, n_fake, conditions)

    work_dir = tempfile.mkdtemp(prefix="lucent_bench_")
    started = time.time()

    # scores[condition][system] = {"y_true": [], "y_score": []}
    scores = {c: {s: {"y_true": [], "y_score": []} for s in SYSTEMS} for c in conditions}
    predict_fn = {"lucent": predictors.lucent_predict, "baseline": predictors.baseline_predict}
    errors = {s: 0 for s in SYSTEMS}

    try:
        for idx, sample in enumerate(samples):
            for cond in conditions:
                try:
                    media_path = perturb.apply(sample.path, cond, work_dir)
                except Exception as exc:
                    logger.warning("perturb %s/%s failed: %s", cond, sample.path, exc)
                    media_path = sample.path
                for system in SYSTEMS:
                    pred = predict_fn[system](media_path)
                    if not pred.ok:
                        errors[system] += 1
                        continue
                    scores[cond][system]["y_true"].append(sample.label)
                    scores[cond][system]["y_score"].append(pred.prob_fake)
                if cond != "clean" and media_path != sample.path and os.path.exists(media_path):
                    try:
                        os.remove(media_path)
                    except OSError:
                        pass
            logger.info("Processed %d/%d", idx + 1, len(samples))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    # Compute metrics. Each system gets its own decision threshold -- Lucent's
    # fused-score threshold and the single-model baseline's threshold are
    # calibrated independently on validation data (see calibrate_fusion.py);
    # previously both systems were scored at Lucent's threshold, which is not
    # a fair per-system operating point.
    system_threshold = {
        "lucent": threshold if threshold is not None else config.CLASSIFY_THRESHOLD / 100.0,
        "baseline": threshold if threshold is not None else config.BASELINE_CLASSIFY_THRESHOLD / 100.0,
    }
    results = {c: {} for c in conditions}
    for cond in conditions:
        for system in SYSTEMS:
            data = scores[cond][system]
            results[cond][system] = metrics_mod.compute(data["y_true"], data["y_score"], system_threshold[system])

    # Robustness deltas vs clean (F1 & AUROC drop)
    robustness = {}
    if "clean" in conditions:
        for system in SYSTEMS:
            base = results["clean"][system]
            robustness[system] = {}
            for cond in conditions:
                if cond == "clean":
                    continue
                cur = results[cond][system]
                robustness[system][cond] = {
                    "f1_delta": _delta(base.get("f1"), cur.get("f1")),
                    "auroc_delta": _delta(base.get("auroc"), cur.get("auroc")),
                }

    return {
        "dataset": {
            "source": source,
            "n_samples": len(samples),
            "n_real": n_real,
            "n_fake": n_fake,
        },
        "config": {
            "visual_model_id": config.VISUAL_MODEL_ID,
            "baseline_model_id": config.BASELINE_MODEL_ID,
            "fusion_relative_contribution": {
                "visual": config.VISUAL_WEIGHT,
                "fft": config.FFT_WEIGHT,
                "provenance": config.PROVENANCE_WEIGHT,
            },
            "lucent_classify_threshold": system_threshold["lucent"],
            "baseline_classify_threshold": system_threshold["baseline"],
            "classify_threshold": system_threshold["lucent"],  # back-compat key
            "conditions": conditions,
        },
        "results": results,
        "robustness": robustness,
        "prediction_errors": errors,
        "duration_seconds": round(time.time() - started, 1),
    }


def _delta(base, cur):
    if base is None or cur is None:
        return None
    return round(cur - base, 4)
