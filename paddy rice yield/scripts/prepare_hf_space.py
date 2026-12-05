"""Assemble dist/hf_space/: exactly the files the app needs, plus the Space's Dockerfile and README card.

Run from the project root:   python scripts/prepare_hf_space.py
Then upload (needs your Hugging Face login, see README.md):
    hf upload <hf-username>/paddycast-lk dist/hf_space . --repo-type space
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf_space"
NEEDED = [
    "app/__init__.py",
    "app/utils.py",
    "app/streamlit_app.py",
    "src",
    "models/final_model.joblib",
    "models/metrics.json",
    "models/feature_list.json",
    "data/processed/paddy_district_season.csv",
    "data/interim/weather_seasonal.csv",
    "data/interim/weather_monthly.csv",
    "reports/figures/model_comparison_test.png",
    "reports/figures/pred_vs_actual_test.png",
    "reports/figures/shap_bar.png",
    "requirements.txt",
    ".streamlit/config.toml",
]


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    for item in NEEDED:
        src = ROOT / item
        dst = OUT / item
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    for name in ["Dockerfile", "README.md"]:
        shutil.copy2(ROOT / "deploy" / "huggingface" / name, OUT / name)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"Ready: {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
