"""Labeled dataset discovery for the benchmark.

Two layouts are supported:

1. Directory with `real/` and `fake/` subfolders (searched recursively):
       data/real/*.mp4|jpg|png ...
       data/fake/*.mp4|jpg ...

2. A manifest CSV with columns `path,label` where label is one of
   {real, fake, 0, 1} (0 = real, 1 = fake). Relative paths are resolved
   against the manifest's directory.

`label` in the returned samples is 1 for FAKE, 0 for REAL.
"""
import csv
import os
from dataclasses import dataclass
from typing import List

from .. import config

_ALL_EXTS = set(config.IMAGE_EXTENSIONS) | set(config.VIDEO_EXTENSIONS)


@dataclass
class Sample:
    path: str
    label: int  # 1 = fake, 0 = real
    kind: str   # image | video


def _kind(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in config.IMAGE_EXTENSIONS:
        return "image"
    if ext in config.VIDEO_EXTENSIONS:
        return "video"
    return "unknown"


def _label_from_str(s: str) -> int:
    s = str(s).strip().lower()
    if s in ("1", "fake", "manipulated", "synthetic"):
        return 1
    if s in ("0", "real", "authentic", "pristine"):
        return 0
    raise ValueError(f"Unrecognised label '{s}' (use real/fake or 0/1).")


def _collect_dir(root: str, label_name: str) -> List[Sample]:
    label = 1 if label_name == "fake" else 0
    base = os.path.join(root, label_name)
    out: List[Sample] = []
    if not os.path.isdir(base):
        return out
    for dirpath, _, files in os.walk(base):
        for f in files:
            ext = os.path.splitext(f)[1].lower().lstrip(".")
            if ext in _ALL_EXTS:
                p = os.path.join(dirpath, f)
                out.append(Sample(path=p, label=label, kind=_kind(p)))
    return out


def load_dataset(source: str) -> List[Sample]:
    if os.path.isdir(source):
        samples = _collect_dir(source, "real") + _collect_dir(source, "fake")
        return sorted(samples, key=lambda s: s.path)

    if os.path.isfile(source) and source.lower().endswith(".csv"):
        base_dir = os.path.dirname(os.path.abspath(source))
        samples: List[Sample] = []
        with open(source, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                path = row.get("path") or row.get("file") or row.get("filepath")
                if not path:
                    continue
                if not os.path.isabs(path):
                    path = os.path.join(base_dir, path)
                label = _label_from_str(row.get("label", ""))
                samples.append(Sample(path=path, label=label, kind=_kind(path)))
        return samples

    raise FileNotFoundError(
        f"Dataset source '{source}' not found. Provide a directory with real/ and "
        f"fake/ subfolders, or a manifest CSV with path,label columns."
    )
