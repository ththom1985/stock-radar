"""Warn early and fail clearly before GitHub rejects an oversized file."""
from __future__ import annotations

import subprocess
from pathlib import Path

MIB = 1024 * 1024
WARN_BYTES = 50 * MIB
LIMIT_BYTES = 100 * MIB


def _publishable_files(root: Path) -> list[Path]:
    """Tracked or new files below data/ and docs/, honouring .gitignore."""
    listing = subprocess.run(
        [
            "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
            "--", "data", "docs",
        ],
        cwd=root, check=True, capture_output=True,
    ).stdout.decode("utf-8")
    return [root / name for name in sorted(set(listing.split("\0"))) if name]


def check_sizes(paths, *, warn_bytes=WARN_BYTES, limit_bytes=LIMIT_BYTES):
    """Return (warnings, errors) as lists of (path, size)."""
    warnings, errors = [], []
    for path in paths:
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size >= limit_bytes:
            errors.append((path, size))
        elif size >= warn_bytes:
            warnings.append((path, size))
    return warnings, errors


def main() -> int:
    warnings, errors = check_sizes(_publishable_files(Path.cwd()))
    for level, title, items in (
        ("warning", "File is approaching the GitHub limit", warnings),
        ("error", "File exceeds the GitHub limit", errors),
    ):
        for path, size in items:
            print(
                f"::{level} title={title}::{path.relative_to(Path.cwd()).as_posix()} "
                f"is {size / MIB:.1f} MiB (limit {LIMIT_BYTES // MIB} MiB)."
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
