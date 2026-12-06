# Project status and handoff (6 Dec 2026)

Read this first if you are picking up the project. Rules for any agent: [CLAUDE.md](../CLAUDE.md). Every choice
made so far, with its reason: [DECISIONS.md](DECISIONS.md) (D1-D63).

## Links (the three the brief asks for)

| What | Link |
|---|---|
| GitHub repo | https://github.com/NavodCaldera/ML-Final-assignment |
| Dataset (published on GitHub) | https://github.com/NavodCaldera/ML-Final-assignment/tree/main/used%20car%20price/data/processed |
| Live app (Streamlit Community Cloud) | https://ml-final-assignment-wxmeow9sb9xxrsszwhcnme.streamlit.app |

## Assignment brief (CM3720) checklist

| Requirement | Status | Where |
|---|---|---|
| 2.1 Sri Lankan dataset | done: 5,680 used cars made 2000 onwards, 13 car models, riyasewana.com + ikman.lk | `data/processed/used_cars_lk.csv` |
| 2.2 Dataset published + data card | done | `data/processed/`, `DATA_CARD.md` |
| 2.3 Complex model vs baselines, tuning, metrics | done: tuned CatBoost chosen on validation (voting, stacking and monotonic LightGBM compared); baselines median lookup, linear regression, decision tree; Optuna tuning; 12-family CV comparison | `models/*.json`, `notebooks/02_explore_and_preprocess.ipynb` |
| 2.4 Application | done: Streamlit, price range + verdict + SHAP + tax what-if | `app/streamlit_app.py` |
| 2.5 Public deployment | done (check it opens in a private window without login) | link above |
| 2.6 Public repo, requirements, README, regular commits | done | this repo |
| Deliverable 4: report | done | `reports/report.pdf` (built from `scripts/make_docs.py`) |
| Deliverable 5: source ZIP | done | `dist/used-car-worth-source.zip` (git-ignored; built by `scripts/make_zip.py`) |
| Deliverable 6: slides PDF | done | `reports/slides.pdf` |
| Submit on Moodle | **not done** (deadline was 4 Dec 2026, so late) | the student uploads report, slides, ZIP |
| 5-minute presentation with live demo | **not done** | slides above |

## Current results (from `models/metrics.json`, 5,680 cars)

* Scope and data rules (D58-D63): cars made 2000 onwards (836 older cars out); years after the model's production
  ended dropped (6); impossible engine sizes (50) and fuels (6) set to missing; town no longer a model input.
  Every rule applies to every split; price outliers are still dropped from training only.
* Chosen model: CatBoost (lowest validation log-RMSE 0.0774; stacking 0.0776, voting 0.0776, LightGBM 0.0797).
* Test, scored once (846 cars): MAPE 5.05 %, median error 3.6 %, R² (log) 0.957; 80 % range covers 82.4 % of test
  cars (mean width Rs. 1.32 M). Without the 9 test cars whose price the train-learned outlier rule flags: MAPE 4.9 %
  (reported only). Hardest models: Corolla 8.3 %, Lancer 6.8 %.
* The app uses the chosen CatBoost (D66): central price = final_model.joblib, range = CatBoost q10 / q90 quantile
  models fitted on train, CQR-calibrated on validation (test coverage 81.9 %). Shown values, after range ordering,
  score test MAPE 5.08 % (report-only).
* 12-model grouped CV (train split): voting 5.21 %, CatBoost 5.26 %, gradient boosting 5.31 %, random forest
  5.33 %, LightGBM 5.33 %, ..., linear regression 6.46 %, kNN 7.97 %.

## Open work

* Rebuilt from the published CSV with `bash scripts/rerun_all.sh --from-dataset` (scope and sanity step included).
  A laptop rebuild from the raw pages applies the same rules inside `build_dataset`.
* The leakage check in `models/ablation.json` still comes from the last run with the local full table (laptop only).
* Possible next step (D63): generations for 8 more models gave LightGBM a small CV gain in the final re-check.
* Known issues from the final review, documented and not fixed in this version (D65): outlier rule falls back to the
  whole model for thin year bands (drops most 2021+ Aquas, Swifts, Priuses, Fits from training); about 10
  near-duplicate pairs across splits; placeholder mileages (12345, 123456); year-unaware engine and fuel rules;
  km per year not monotone-constrained. Fixing them needs a retrain and a disclosed re-score of the test set.
* Dataset published on Kaggle (https://www.kaggle.com/datasets/navodcaldera/sri-lanka-used-car-asking-prices-2026, CC BY-NC-SA 4.0) with a copy on GitHub (`data/processed`: CSV,
  DATA_CARD.md, tax_table.csv) (D67).

Still for the student: proof-read the PDFs, check the app opens without login, submit on Moodle, prepare the talk.
