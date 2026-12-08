"""Build a class-balanced sample from a manifest CSV for benchmarking.

De-duplicates by physical path first (defensive against any future manifest
duplication bugs -- see the fake-row-collision bug this guarded against
previously) before sampling.
"""
import argparse
import os

import pandas as pd

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-class", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    df = df[df["label"].notna()].drop_duplicates(subset=["path"])

    reals = df[df["label"] == "real"].sample(n=args.n_per_class, random_state=args.seed)
    fakes = df[df["label"] == "fake"].sample(n=args.n_per_class, random_state=args.seed)
    out = pd.concat([reals, fakes])[["path", "label"]].reset_index(drop=True)
    # Write absolute paths: lucent/benchmark/dataset.py joins any relative path
    # against the OUTPUT manifest's own directory, which double-prefixes when
    # (as here) the source manifest's paths were already relative to a
    # different base (the backend working directory).
    out["path"] = out["path"].apply(lambda p: os.path.abspath(p))
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} rows to {args.out}: {out['label'].value_counts().to_dict()}")
