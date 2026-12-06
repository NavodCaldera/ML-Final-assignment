# Report outline: Is This Used Car Worth Buying?

Headings follow the brief's deliverable 4. Every number is copied from the file in brackets, never typed from memory.

## Title page
- Title, name, index number, CM3720, date. Links: GitHub repo, dataset (Kaggle / HF), deployed app (README links table).

## 1. Problem statement
- Imports suspended 2020 to Feb 2025, reopened under the 2025 gazette excise rates; prices high and opaque.
- Buyer question: is this asking price fair? Output = range + verdict + explanation + tax what-if.
- What is new vs earlier Sri Lankan work (docs/RELATED_WORK.md, DECISIONS D2, D3).

## 2. Dataset description
- Source riyasewana.com; polite cached crawl (3 s delay, honest UA, robots.txt); terms risk and facts-only decision (D10);
  takedown route; the crawl stop (HTTP 429) and model coverage [DATA_CARD.md Coverage line].
- Rows, models, dates, per-model counts, split sizes [DATA_CARD.md, reports/cleaning_summary.json].
- Column dictionary summary [DATA_CARD.md Columns].
- Tax table: gazettes 2418/43, 2421/42, 2434/04; verified / needs_check rows [tax_table.csv, SOURCES.md]; excise share
  [cleaning_summary.json -> excise_available_share].
- EDA figures [reports/figures/eda_*.png].

## 3. Preprocessing
- Parsing (Rs. / lakhs / M, mileage, cc); personal-data scrub (phones, emails, links, plates; D17).
- Cleaning rules and drop counts [cleaning_summary.json -> removed_by_reason]; blank-not-drop (D18).
- Duplicates: fingerprint + TF-IDF > 0.9 (D19) [duplicate_listings_removed].
- Grouped 70/15/15 split by duplicate group within each model (D6, D19); town kept in the data but dropped as an input (D62); scope 2000+ and model rules (D58-D61).
- Three feature tiers (PLAN §6); excise estimate meaning (D16); target log(price) (D5).

## 4. Model selection and tuning
- Baselines: median by (model, year), linear regression, decision tree [models/metrics_baselines.json].
- CatBoost; LightGBM with monotonic constraints (D7); stacking / voting. Why: non-linearity, high-cardinality
  categoricals, native missing values.
- Optuna: trials, search spaces, best params, grouped 5-fold CV RMSE [models/tuning_results.json]; plots
  [reports/figures/tuning_*.png].
- Choice: lowest validation log-RMSE [models/metrics.json -> chosen].

## 5. Evaluation results
- MAE, RMSE (LKR), MAPE, median APE, R² (log): validation for all, test once for chosen [metrics.json,
  metrics_baselines.json; README results block].
- Ablation tiers 1 -> 1+2 -> 1+2+3 and leakage check [models/ablation.json, reports/results.md]; honest if tax does
  not help.
- Interval coverage and width [metrics.json -> intervals]; per-segment errors [reports/results.md].
- SHAP bar, beeswarm, 3 waterfalls, excise dependence [reports/figures/shap_*.png, reports/shap_notes.md].

## 6. Application and deployment
- Streamlit app: inputs, four tabs, verdict thresholds, what-if caption, out-of-range warnings; one screenshot per tab.
- Streamlit Community Cloud, Python 3.12, app/requirements.txt; HF Spaces backup (docs/DEPLOYMENT.md). Public link.
- Dataset packaging with the facts-only check (src/data/package_dataset.py); repo history, tests, ruff.

## 7. Limitations and future improvements
- PLAN §13: asking prices; unverified claims; excise only; association not causation; one snapshot; no photos;
  limited models.
- Partial crawl coverage (DATA_CARD.md); newest-200 sample (D13); town not district (D14); tax table status; known data issues (D65).
- Future: resume crawl, town->district, fix the D65 data issues, customs + CBSL, EVs, weekly rescrape + market monitor, image model.

## 8. References
- riyasewana.com; gazettes (SOURCES.md); papers (RELATED_WORK.md); CatBoost, LightGBM, Optuna, SHAP, Streamlit docs;
  CQR paper if used.
