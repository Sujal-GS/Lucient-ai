#!/usr/bin/env python
"""Lucent.AI benchmark CLI.

Compare Lucent's multi-signal fusion against a single-model baseline on a labeled
dataset, measuring precision / recall / F1 / AUROC and robustness under
compression, resize and noise.

Usage:
    cd /app/backend
    python scripts/run_benchmark.py --data /app/sample_data --out /app/reports
    python scripts/run_benchmark.py --data manifest.csv --limit 20 \
        --conditions clean,noise --threshold 0.5

Dataset layout:
    <data>/real/*  and  <data>/fake/*         (videos and/or images)
  OR a manifest CSV with columns:  path,label  (label = real/fake or 0/1)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lucent.benchmark import report, runner  # noqa: E402


def _print_table(results):
    print("\n" + "=" * 78)
    ds = results["dataset"]
    print(f"Dataset: {ds['n_samples']} samples (real {ds['n_real']} / fake {ds['n_fake']})")
    print(f"Runtime: {results['duration_seconds']}s | errors: {results['prediction_errors']}")
    print("=" * 78)
    for cond in results["config"]["conditions"]:
        print(f"\n[{cond.upper()}]")
        print(f"  {'system':<22}{'prec':>8}{'recall':>8}{'f1':>8}{'auroc':>8}{'acc':>8}{'n':>5}")
        for system in ("lucent", "baseline"):
            m = results["results"][cond][system]
            name = "Lucent (fusion)" if system == "lucent" else "Baseline (single)"

            def f(v):
                return f"{v:.3f}" if isinstance(v, float) else "  —  "

            print(f"  {name:<22}{f(m['precision']):>8}{f(m['recall']):>8}{f(m['f1']):>8}{f(m['auroc']):>8}{f(m['accuracy']):>8}{m['n']:>5}")
    print("\n" + "=" * 78)


def main():
    ap = argparse.ArgumentParser(description="Lucent.AI benchmark: fusion vs single-model baseline")
    ap.add_argument("--data", required=True, help="Dataset dir (real/ fake/) or manifest CSV")
    ap.add_argument("--out", default="/app/reports", help="Output directory for reports")
    ap.add_argument("--limit", type=int, default=None, help="Max samples (balanced) for a quick run")
    ap.add_argument("--threshold", type=float, default=None, help="P(fake) decision threshold [0-1]")
    ap.add_argument("--conditions", default=None, help="Comma list: clean,compression,resize,noise")
    args = ap.parse_args()

    conditions = args.conditions.split(",") if args.conditions else None

    try:
        results = runner.run_benchmark(
            source=args.data, conditions=conditions, limit=args.limit, threshold=args.threshold
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        sys.exit(2)

    _print_table(results)
    paths = report.write_all(results, args.out)
    print("Reports written:")
    for k, p in paths.items():
        print(f"  {k.upper():5} {p}")


if __name__ == "__main__":
    main()
