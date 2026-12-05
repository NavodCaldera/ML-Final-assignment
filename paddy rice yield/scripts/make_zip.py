"""Create the source-code ZIP for submission: dist/PaddyCast-LK-source.zip

Only files tracked by git are included, so the virtual environment, caches, logs, the dist/ folder and the course
brief (all gitignored) are left out automatically. The raw source data (~3 MB) IS included, so the examiner can
rebuild the dataset offline.

Run from the project root:   python scripts/make_zip.py
"""

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "PaddyCast-LK-source.zip"


def tracked_files() -> list[str]:
    result = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [line for line in result.stdout.splitlines() if line.strip()]


def main() -> None:
    files = tracked_files()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(ROOT / name, arcname=f"PaddyCast-LK/{name}")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
