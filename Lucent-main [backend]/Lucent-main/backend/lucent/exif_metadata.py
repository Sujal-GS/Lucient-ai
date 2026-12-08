"""Real technical/EXIF metadata extraction via ExifTool (https://exiftool.org).

This is NOT a forensic risk signal and is never used to compute a fake/real
score -- it's a supplementary, purely-informational technical metadata dump
for advanced/technical viewing, shown on request via a dedicated "EXIF Data"
button. All values come directly from ExifTool's real output on the ORIGINAL
uploaded file, plus real hashes computed from that same file -- nothing here
is fabricated, simulated, or estimated.

The "System" tag group (ExifTool's FileName/Directory/FilePermissions/local
file dates) describes the server's own temp-file path, not the user's
original file, and is deliberately dropped -- it would leak local filesystem
structure and show a random temp filename instead of anything meaningful.

Requires the actual ExifTool binary (Phil Harvey's tool, GPL/Artistic
license) to be installed separately -- see config.EXIFTOOL_PATH. Degrades to
`{"available": False, ...}` if it isn't installed, exactly like the other
optional signals (Gemini) -- the rest of the pipeline never depends on this.
"""
import json
import logging
import subprocess

from . import config

logger = logging.getLogger("lucent.exif")

# Server-local temp-file info, not the user's file -- see module docstring.
_DROPPED_GROUPS = {"System"}


def _split_group(tag: str):
    """'QuickTime:MajorBrand' -> ('QuickTime', 'MajorBrand'). Tags with no
    group prefix (rare) fall into an 'Other' bucket."""
    if ":" in tag:
        group, key = tag.split(":", 1)
        return group, key
    return "Other", tag


def _unavailable(error: str) -> dict:
    return {"available": False, "error": error, "key_info": {}, "groups": {}, "field_count": 0}


def _format_bytes(n: int) -> str:
    size = float(n)
    for unit in ("bytes", "kB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "bytes" else f"{size:.0f} {unit}"
        size /= 1024
    return f"{n} bytes"


def analyze(file_path: str, display_filename: str, file_size: int, mime_type: str, hashes: dict) -> dict:
    """Run ExifTool on the original file and return its real output grouped
    by tag group (QuickTime, Track1, Composite, File, ...), matching
    ExifTool's own -G1 grouping, plus a "Key Information" summary built from
    real values (the caller's display filename/size/mime + real file hashes,
    not the server's temp-file path). Never raises.
    """
    if not config.EXIFTOOL_PATH:
        return _unavailable("ExifTool is not installed on this server (see https://exiftool.org).")

    try:
        proc = subprocess.run(
            [config.EXIFTOOL_PATH, "-json", "-a", "-G1", "-api", "largefilesupport=1", file_path],
            capture_output=True,
            timeout=config.EXIFTOOL_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return _unavailable("ExifTool timed out.")
    except Exception as exc:
        logger.warning("ExifTool invocation failed: %s", type(exc).__name__)
        return _unavailable("ExifTool could not be run.")

    if proc.returncode != 0 and not proc.stdout:
        stderr = (proc.stderr or b"").decode("utf-8", "replace").strip()
        return _unavailable(stderr or "ExifTool returned no output.")

    try:
        parsed = json.loads(proc.stdout.decode("utf-8", "replace"))
    except Exception:
        return _unavailable("Could not parse ExifTool output.")

    if not parsed:
        return _unavailable("ExifTool returned no metadata.")

    record = parsed[0]
    groups: dict = {}
    field_count = 0
    duration = None
    dimensions = None
    for tag, value in record.items():
        if tag == "SourceFile":
            continue
        group, key = _split_group(tag)
        if group in _DROPPED_GROUPS:
            continue
        groups.setdefault(group, {})[key] = value
        field_count += 1
        if key == "Duration" and duration is None:
            duration = value
        if key == "ImageSize" and dimensions is None:
            dimensions = value

    # Order groups the same way a typical metadata report does: composite
    # summary first, container format, then per-track detail.
    priority = ["Composite", "File", "QuickTime", "EXIF", "IPTC", "XMP"]
    ordered = {g: groups[g] for g in priority if g in groups}
    for g in sorted(groups.keys()):
        if g not in ordered:
            ordered[g] = groups[g]

    key_info = {
        "Filename": display_filename,
        "File Type": mime_type,
        "File Size": groups.get("File", {}).get("FileSize", _format_bytes(file_size)),
        **({"Duration": duration} if duration else {}),
        **({"Dimensions": dimensions} if dimensions else {}),
        "MD5": hashes.get("md5"),
        "SHA1": hashes.get("sha1"),
        "SHA256": hashes.get("sha256"),
    }

    return {
        "available": True,
        "error": None,
        "exiftool_version": record.get("ExifTool:ExifToolVersion"),
        "key_info": key_info,
        "groups": ordered,
        "field_count": field_count,
    }
