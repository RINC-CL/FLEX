"""Track truncated image loads during training (shared across DataLoader workers)."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

MAX_TRUNCATED_IMAGES = 50


class TruncatedImageLimitExceeded(RuntimeError):
    """Raised when unique truncated image count exceeds MAX_TRUNCATED_IMAGES."""


def _stats_path() -> Path | None:
    raw = os.environ.get("PYPRISM_TRUNCATED_IMAGE_STATS")
    return Path(raw) if raw else None


def init_truncated_image_stats(output_dir: str) -> None:
    """Reset counter file for a new training run."""
    stats_file = Path(output_dir) / ".truncated_image_stats.json"
    os.environ["PYPRISM_TRUNCATED_IMAGE_STATS"] = str(stats_file)
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    stats_file.write_text(json.dumps({"count": 0, "paths": []}, ensure_ascii=False), encoding="utf-8")


def record_truncated_image(image_path: str) -> None:
    """Record a unique truncated image; abort training if limit exceeded."""
    stats_file = _stats_path()
    if stats_file is None:
        return

    path_str = str(image_path)
    with open(stats_file, "r+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            data = json.load(f)
            if path_str not in data["paths"]:
                data["paths"].append(path_str)
                data["count"] = len(data["paths"])
            count = int(data["count"])
            if count > MAX_TRUNCATED_IMAGES:
                raise TruncatedImageLimitExceeded(
                    f"Truncated image count {count} exceeds limit {MAX_TRUNCATED_IMAGES}. "
                    f"Last: {path_str}"
                )
            f.seek(0)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.truncate()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def get_truncated_image_stats() -> dict:
    stats_file = _stats_path()
    if stats_file is None or not stats_file.exists():
        return {"count": 0, "paths": []}
    with open(stats_file, encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            return json.load(f)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def format_truncated_image_report() -> str:
    data = get_truncated_image_stats()
    count = int(data.get("count", 0))
    paths: list[str] = list(data.get("paths", []))
    lines = [
        f"Truncated images (unique): {count} (limit {MAX_TRUNCATED_IMAGES})",
    ]
    if paths:
        lines.append("Paths:")
        for p in paths[:20]:
            lines.append(f"  - {p}")
        if len(paths) > 20:
            lines.append(f"  ... and {len(paths) - 20} more")
    return "\n".join(lines)
