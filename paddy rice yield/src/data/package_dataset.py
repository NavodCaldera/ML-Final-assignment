"""Prepare the dataset for upload to Kaggle and Hugging Face (no upload is done here: that needs your accounts).

Creates two folders:
    dist/kaggle/        paddy_district_season.csv, DATA_CARD.md, dataset-metadata.json  (Kaggle CLI format)
    dist/huggingface/   paddy_district_season.csv, README.md  (Hugging Face shows README.md as the dataset card;
                        its YAML header sets the licence, task and tags)

Run from the project root:
    python -m src.data.package_dataset
Then follow the upload steps printed at the end (also in docs/DEPLOYMENT.md).
"""

from __future__ import annotations

import json
import shutil

from src.config import DATASET_PATH, PROJECT_ROOT

DIST = PROJECT_ROOT / "dist"
CARD = PROJECT_ROOT / "DATA_CARD.md"
KAGGLE_META = PROJECT_ROOT / "kaggle" / "dataset-metadata.json"

HF_HEADER = """---
license: cc-by-4.0
pretty_name: Sri Lanka District Paddy Yield and Seasonal Weather (1979-2026)
language:
- en
size_categories:
- 1K<n<10K
task_categories:
- tabular-regression
tags:
- agriculture
- rice
- paddy
- sri-lanka
- weather
- time-series
configs:
- config_name: default
  data_files: paddy_district_season.csv
---

"""


def main() -> None:
    if not DATASET_PATH.exists():
        raise SystemExit("dataset not found: run python -m src.data.build_dataset first")

    kaggle_dir, hf_dir = DIST / "kaggle", DIST / "huggingface"
    for folder in (kaggle_dir, hf_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        shutil.copy(DATASET_PATH, folder / DATASET_PATH.name)

    shutil.copy(CARD, kaggle_dir / "DATA_CARD.md")
    meta = json.loads(KAGGLE_META.read_text(encoding="utf-8"))
    (kaggle_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (hf_dir / "README.md").write_text(HF_HEADER + CARD.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"Ready: {kaggle_dir}  and  {hf_dir}")
    if meta["id"].startswith("YOUR_KAGGLE_USERNAME"):
        print("Before the Kaggle upload: replace YOUR_KAGGLE_USERNAME in kaggle/dataset-metadata.json, then rerun.")
    print("Kaggle:       kaggle datasets create -p dist/kaggle --public")
    print("Hugging Face: hf upload <hf-username>/sri-lanka-paddy-yield dist/huggingface . --repo-type dataset")


if __name__ == "__main__":
    main()
