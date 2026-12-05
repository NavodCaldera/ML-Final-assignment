"""Build the Hugging Face Space upload folder: dist/hf_space/ (docs/DEPLOYMENT.md, section 2).

Copies app/, src/, models/, data/reference/, requirements.txt and .streamlit/config.toml, and writes the Dockerfile
and the Space README header. Uploading stays a manual step that needs the user's approval (CLAUDE.md rule 5).

Run from the project folder:   python scripts/build_space.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf_space"
DIRS = ["app", "src", "models", "data/reference"]
FILES = ["requirements.txt", ".streamlit/config.toml"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "gazettes", ".env", "kaggle.json")

DOCKERFILE = """FROM python:3.12-slim
# LightGBM needs the OpenMP runtime (libgomp1), which the slim image does not include.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
# Hugging Face runs Spaces as a non-root user with id 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
"""

README = """---
title: Used Car Worth LK
sdk: docker
app_port: 7860
---

Is this used car worth buying? A tax-aware fair-value and deal checker for Sri Lanka's used car market.
"""


def build(root: Path = ROOT, out: Path = OUT) -> list[str]:
    """Recreate `out` from `root`; return the copied paths (relative, POSIX)."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for d in DIRS:
        if (root / d).is_dir():
            shutil.copytree(root / d, out / d, ignore=SKIP)
    for f in FILES:
        if (root / f).is_file():
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / f, out / f)
    (out / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def main() -> None:
    files = build()
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(files)} files")


if __name__ == "__main__":
    main()
