#!/usr/bin/env bash
# Rebuild everything from the cached raw listings: parse -> dataset -> models -> reports -> notebooks -> ZIP.
# Run from "used car price/". Stops at the first failing step.
set -euo pipefail
P=../.venv/Scripts/python.exe
step() { echo "=== $*"; }

step parse;   $P -m src.data.parse_listings 2>&1 | tail -3
step dataset; $P -m src.data.build_dataset 2>&1 | grep -E '"final_rows"|rows_per_split' -A0 || true
for m in src.eda src.models.baselines src.models.tune src.models.train src.models.intervals src.models.ablation \
         src.models.evaluate src.models.per_model src.explain.shap_analysis src.data.data_card src.data.package_dataset; do
  step "$m"; $P -m "$m" 2>&1 | grep -v -i "warning\|plot_\|ax =" | tail -8
done
$P -c "from src.models.evaluate import write_results_md as w; w()"
$P scripts/update_readme.py
$P scripts/build_space.py | tail -1
step notebooks
(cd notebooks && for nb in 01_eda.ipynb 02_explore_and_preprocess.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 \
    --ExecutePreprocessor.kernel_name=used-car "$nb" 2>&1 | tail -1
done)
step docs; $P scripts/make_docs.py | tail -2
step zip;  $P scripts/make_zip.py | tail -1
step checks; $P -m ruff check . | tail -1; $P -m pytest -q 2>&1 | tail -1
