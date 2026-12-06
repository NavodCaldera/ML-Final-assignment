#!/usr/bin/env bash
# Rebuild everything: parse -> dataset -> models -> reports -> notebooks -> ZIP. Run from "used car price/".
#
#   bash scripts/rerun_all.sh                 # on the student's laptop (has data/raw, the scraped pages)
#   bash scripts/rerun_all.sh --from-dataset  # anywhere else, e.g. a cloud / browser session: starts from the
#                                             # published data/processed/used_cars_lk.csv (raw pages stay local, D10)
#
# Environment overrides: PYTHON (default: ../.venv/Scripts/python.exe if present, else python),
# KERNEL (Jupyter kernel for the notebooks; default: used-car if registered, else python3).
set -euo pipefail
if [ -z "${PYTHON:-}" ]; then
  if [ -x ../.venv/Scripts/python.exe ]; then PYTHON=../.venv/Scripts/python.exe; else PYTHON=python; fi
fi
P=$PYTHON
KERNEL=${KERNEL:-$($P -m jupyter kernelspec list 2>/dev/null | grep -q used-car && echo used-car || echo python3)}
step() { echo "=== $*  ($(date +%H:%M))"; }

if [ "${1:-}" != "--from-dataset" ]; then
  step parse;   $P -m src.data.parse_listings 2>&1 | tail -3
  step dataset; $P -m src.data.build_dataset 2>&1 | grep -E '"final_rows"' || true
else
  step scope;   $P -m src.data.scope   # D58; changes nothing if the published CSV is already in scope
fi
for m in src.eda src.models.baselines src.models.tune src.models.train src.models.intervals src.models.ablation \
         src.models.evaluate src.models.per_model src.explain.shap_analysis src.data.data_card src.data.package_dataset; do
  step "$m"; LOG=$(mktemp); $P -m "$m" > "$LOG" 2>&1 || { tail -30 "$LOG"; exit 1; }
  { grep -v -i "warning\|plot_\|ax =" "$LOG" || true; } | tail -8; rm -f "$LOG"
done
$P scripts/make_report_figures.py
$P scripts/app_model_score.py   # D65: report-only test score of the model the app shows
$P -c "from src.models.evaluate import write_results_md as w; w()"
$P scripts/update_readme.py
$P scripts/build_space.py | tail -1
step "notebooks (kernel $KERNEL)"
(cd notebooks && for nb in 01_eda.ipynb 02_explore_and_preprocess.ipynb; do
  $P -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 \
    --ExecutePreprocessor.kernel_name="$KERNEL" "$nb" 2>&1 | tail -1
done)
step docs; $P scripts/make_docs.py | tail -2 || echo "PDF step needs a Chromium/Edge browser; the HTML is still written"
step zip;  $P scripts/make_zip.py | tail -1
step checks; $P -m ruff check . | tail -1; $P -m pytest -q 2>&1 | tail -1
