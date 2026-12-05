"""Create the source-code ZIP for submission: dist/used-car-worth-source.zip

Only files tracked by git in this folder are included, so the virtual environment, caches, scraped pages, parsed text
(data/raw/, data/interim/), dist/ and the course brief (all gitignored) are left out automatically. Secrets are
skipped even if they were ever tracked by mistake.

Run from the project folder:   python scripts/make_zip.py
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "used-car-worth-source.zip"
NEVER = {".env", "kaggle.json", "Assessment_Guidelines.pdf"}


def tracked_files() -> list[str]:
    """Paths tracked by git under this folder, relative to it."""
    result = subprocess.run(["git", "ls-files", "-z", "."], cwd=ROOT, capture_output=True, text=True, check=True)
    return [name for name in result.stdout.split("\0") if name]


def select(files: list[str]) -> list[str]:
    return [name for name in files if PurePosixPath(name).name not in NEVER]


def main() -> None:
    files = [name for name in select(tracked_files()) if (ROOT / name).is_file()]
    if not files:
        raise SystemExit("git ls-files returned nothing: commit the project first")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(ROOT / name, arcname=f"used-car-worth/{name}")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
