# Report outline: PaddyCast LK

A section-by-section plan for the written report. The headings follow the brief (section 3, deliverable 4). These are
notes and pointers, not finished prose: write each section in your own words. Figures are in `reports/figures/`,
numbers in `reports/results.md`, `reports/shap_notes.md` and `models/metrics.json`.

Suggested length: 6–8 pages plus figures. Put the three links on the first page.

---

## 0. Title page and links

- Title: *PaddyCast LK: Explainable district-level paddy yield prediction for Sri Lanka with tuned tree
  ensembles*. The original working title said "stacked ensemble", but stacking lost on validation and the
  deployed model is a voting ensemble, so the title should not promise stacking.
- Module CM3720 Machine Learning, your name and index number, date.
- Links (also in the README):
  - GitHub repository: https://github.com/NavodCaldera/ML-Final-assignment/tree/main/paddy%20rice%20yield
  - Dataset: Kaggle link, Hugging Face link
  - Deployed app: the Streamlit Community Cloud URL

## 1. Problem statement

- Rice is the staple food; paddy is grown in two seasons, Maha (Oct–Mar, north-east monsoon) and Yala (Apr–Sep).
- DCS publishes district yields months after each harvest. An earlier estimate supports food-security and import
  planning and shows which districts may need help.
- Why it matters now: the 2021 agrochemical import ban. Maha 2021/22's national yield (district yields weighted by
  harvested extent) was 37% below Maha 2020/21 (2,831 vs 4,505 kg/ha; `eda_yield_trend.png`).
- The ML task:
  - Regression of `yield_kg_per_ha` for one district and season.
  - Inputs known by harvest time: weather, sown extent, irrigation mix, past yields.
- Why yield per hectare and not production: production follows the area planted, so R² would be inflated.
- Related work (4 papers, see the README) and how this project differs:
  - yield per hectare instead of production,
  - time-based evaluation,
  - tuned stacking and voting against baselines,
  - SHAP,
  - a deployed app.

## 2. Dataset description

- **Sources:**
  - DCS Paddy Statistics: 8 workbooks (sown extent with major / minor / rainfed split, harvested extent,
    production, yield; 1979–2025).
  - NASA POWER monthly point data.
  - FAO GIEWS briefs (fertilizer-shock flag).
- **Size:** 2,375 rows (25 districts × 95 seasons), 38 columns, 2,274 with an official yield.
- **Modelling rows:** 2,035, from harvest year 1984.
- **Unit of analysis and season labelling:** `season_year` = harvest year (`DATA_CARD.md`).
- **Published:** Kaggle and Hugging Face, with the data card. Licence: CC BY 4.0 for the compilation, crediting DCS
  and NASA.
- **Figures:** `eda_missing_yield.png` (gaps are in the war-affected North and East), `eda_yield_by_district.png`.
- **Key EDA facts** (from `notebooks/01_eda.ipynb`):
  - Persistence is strong (Spearman 0.78 with last year's yield).
  - Irrigation share matters (0.55).
  - The rainfall anomaly barely relates to the yield change (−0.05).
  - 20 of the 34 falls larger than 1,500 kg/ha are fertilizer-crisis seasons.
- **Data-quality findings** (shows you understood the data):
  - 0 kg/ha codes treated as missing (D7).
  - The "-" rule (D6).
  - Net vs gross extent (production ≈ 0.88 × harvested × yield).
  - Mismatched production figures in the source (D27, data card limitation 7):
    - In 22 Maha seasons the DCS district production figures sit against the wrong districts. Sorted by size,
      they match harvested × yield; as printed, they don't.
    - The figures are kept as published, flagged by `production_reliable`, and never used as features.
  - Scheme areas merged from 2018 (D8).
  - NASA POWER rainfall drift (D13, data card limitation 10).
  - Duplicate weather cells (D11).

## 3. Preprocessing and feature engineering

- **Parsing:** layout detected from content, unit check in the title rows, header typos fixed by position,
  25 harmonised district names.
- **Missing values:** never imputed for the target. Trees route NaN natively; the linear baseline uses a median
  imputer fitted on training rows. Link this to MCAR / MAR / MNAR from the course: the gaps are not random (war
  years).
- **Features** (with reasons):
  - Lags: same season last year, previous season, 3-season mean.
  - `log_sown_extent` (skewed) and `sown_change_ratio`.
  - Irrigation shares.
  - Season-window weather: total, early / mid / late rain, dry months, temperature, humidity, solar, wind.
  - `rain_anomaly_pct`, computed inside the pipeline from training years only (D12).
- **Encoding per model:**
  - One-hot for linear regression.
  - Native categories for LightGBM / XGBoost, strings for CatBoost.
  - Fixed integer codes for the random forest and decision tree (`CategoryEncoder`).
- **Leakage controls (a key point for the viva):**
  - Time split.
  - Post-harvest columns (harvested extent, production) excluded.
  - Climatology fitted on training rows only.
  - Lags use only earlier seasons, which is tested.

## 4. Model selection and tuning

- **Split:** train 1984–2013 (1,422), validation 2014–2019 (294), test 2020–2026 (319), about 70 / 14 / 16%. Why
  not random: trends and lags would leak the future.
- **Baselines:**
  - Naive (same season last year, with fallbacks).
  - Linear regression.
  - Decision tree (depth and leaf size by GridSearchCV over year folds).
- **Why boosting + bagging + ensembles:**
  - Small, tabular, mixed-type, non-linear data.
  - Boosting lowers bias; bagging (random forest) lowers variance, as in the course formula ρσ² + (1−ρ)σ²/B.
  - Members whose errors are only partly correlated combine well.
- **Tuning:**
  - Optuna TPE, seed 42.
  - Objective = pooled RMSE over expanding-window folds (validate on each of 2008–2013, train on earlier years).
  - Trials: LightGBM 50, CatBoost 30, XGBoost 40, RF 30.
  - Table of search spaces and best settings (`models/tuning_results.json`).
  - Figures: `tuning_history_*.png`, `tuning_importance_*.png`.
- **Ensembles:**
  - Voting, equal and CV-weighted (weights ∝ 1/CV-MSE from tuning, not validation; D18).
  - Stacking: custom `TimeSeriesStackingRegressor` with a RidgeCV meta-model on out-of-fold predictions from year
    folds (D17). Explain why sklearn's `StackingRegressor` (K-fold) would leak the future.
  - Stacking without XGBoost (D19).
- **Selection rule:** lowest validation RMSE, then refit on 1984–2019 and test once (D20).

Tuning results (`models/tuning_results.json`; CV = pooled RMSE over the 2008–2013 year folds):

| Model | Trials | Best CV RMSE (kg/ha) | Time | Best settings |
|---|---|---|---|---|
| CatBoost | 30 | 481.5 | 2.8 min | iterations 539, learning_rate 0.0635, depth 4, l2_leaf_reg 3.1, random_strength 0.0408, bagging_temperature 0.721 |
| XGBoost | 40 | 482.6 | 9.9 min | n_estimators 640, learning_rate 0.0189, max_depth 6, min_child_weight 4.05, subsample 0.769, colsample_bytree 0.402, reg_lambda 0.398 |
| LightGBM | 50 | 493.1 | 2.3 min | n_estimators 1051, learning_rate 0.023, num_leaves 35, min_child_samples 7, subsample 0.882, colsample_bytree 0.625, reg_lambda 0.917 |
| Random forest | 30 | 505.1 | 3.9 min | n_estimators 262, max_depth 16, min_samples_leaf 1, max_features 0.79 |

- Points to make:
  - CatBoost and XGBoost reach almost the same CV error.
  - LightGBM's most important hyperparameter was `min_child_samples` (0.58 importance): how many rows a leaf
    needs matters with only about 1,400 training rows.
  - Look at each optimisation-history plot to see whether the search had settled.

## 5. Evaluation results

- **Metrics:** RMSE (used to choose, penalises big misses), MAE, MAPE, R² (= 1 − relative squared error).
- **Tables:** validation and test for all 11 models (`reports/results.md`), and test without the fertilizer seasons.

| Model | Type | Validation RMSE | Test RMSE | Test MAE | Test MAPE | Test R² | Test RMSE, no crisis seasons |
|---|---|---|---|---|---|---|---|
| **Voting (equal weights)** (chosen) | **ensemble** | 474 | 736 | 510 | 15.8% | 0.40 | 450 |
| Random forest | tuned tree model | 475 | 763 | 535 | 16.4% | 0.36 | 477 |
| Voting (CV weights) | ensemble | 475 | 735 | 510 | 15.8% | 0.40 | 449 |
| LightGBM | tuned tree model | 482 | 732 | 510 | 15.7% | 0.41 | 450 |
| XGBoost | tuned tree model | 485 | 714 | 491 | 15.1% | 0.43 | 446 |
| CatBoost | tuned tree model | 498 | 760 | 536 | 16.6% | 0.36 | 471 |
| Linear regression | baseline | 506 | 734 | 524 | 16.2% | 0.40 | 450 |
| Stacking (without XGBoost) | ensemble | 510 | 788 | 554 | 17.2% | 0.31 | 487 |
| Stacking (4 models) | ensemble | 532 | 801 | 567 | 17.6% | 0.29 | 495 |
| Naive (same season last year) | baseline | 570 | 790 | 586 | 16.9% | 0.31 | 584 |
| Decision tree | baseline | 578 | 732 | 542 | 15.9% | 0.41 | 522 |


**What the numbers say:**

- **Validation:** the chosen model is an equal-weight vote of the four tuned tree models. It beats every
  baseline: RMSE 474 against 506 for linear regression (−6.4%) and 570 for the naive "same as last year" forecast
  (−17%).
- **Test:**
  - The model clearly beats only the naive forecast (RMSE −7%, MAE −13%).
  - It does **not** clearly beat the other baselines. Its RMSE is 736 against 734 for linear regression and 732 for
    the decision tree, although its MAE is lower: 510 against 524 and 542.
- **The fertilizer crisis:**
  - Most of the test error comes from the 2021–22 crisis seasons, and no training year is like them. Every model
    over-predicted Maha 2021/22; the chosen one by a median of about 1,900 kg/ha per district.
  - Without those three seasons the ensemble's RMSE is 450 (R² 0.76). That is level with linear regression (450)
    and well below the decision tree (522) and naive (584).
- **Why the ensemble does not pull ahead on the test years:**
  1. Most of the signal is last year's yield, and that relationship is close to linear, which suits linear
     regression.
  2. Tree models cannot extrapolate the rising yield trend or the drifting rainfall beyond the training years.
  3. The crisis seasons dominate the squared error.
  4. There is little data (1,716 rows for the final fit).
- **XGBoost alone** had the lowest test RMSE (714), but it was only fourth on validation. The model is chosen on
  validation and never on test, so XGBoost's luck on the test years does not change the choice.
- **Stacking did worst of the ensembles.**
  - With only about 290 out-of-fold rows of highly correlated predictions, the RidgeCV meta-model learned
    unstable, partly negative weights.
  - Its best penalty was at the top of the search grid, which is tiny for predictions measured in kg/ha.
  - It was not chosen, and nothing was changed after the test scores were seen.

**Possible improvements**, not applied, so that the test stays a fair check:

- non-negative stacking weights with a rescaled penalty,
- predicting the change from last year's yield instead of the level,
- a linear member in the ensemble,
- CHIRPS rainfall.

Each would need checking on seasons DCS has not yet published.

- **Figures:**
  - `model_comparison_validation.png`, `model_comparison_test.png`
  - `pred_vs_actual_test.png`
  - `residuals_by_year_test.png` (the crisis seasons)
  - `district_error_test.png`
- **Explainability (SHAP):**
  - Exact ensemble SHAP via the linearity axiom, checked with efficiency.
  - Global: `shap_bar.png`, `shap_beeswarm.png`.
  - Dependence: `shap_dependence_rainfall.png`, `shap_dependence_temperature.png`.
  - Local: `shap_waterfall_*.png`.
  - Plain-language notes are in `reports/shap_notes.md`.

- **SHAP findings** (`reports/shap_notes.md`, test years):
  - **Group shares:** past yields 51%, year trend 20%, weather 14%, irrigation and planting 11%, place and
    season 3%, scheme-area reporting 2%.
  - **Top features (mean |SHAP|):** 3-season average yield 397 kg/ha, year 251, same season last year 129,
    previous season 108, major-irrigation share 80.
  - **The trend:** the year effect is positive for every test year and flat (trees cannot extrapolate beyond the
    training years). This links to the "why the ensemble does not beat linear regression" discussion.
  - **Weather:** heavy mid-season rain (months 3–4) lowers predictions by up to about 200 kg/ha. Very wet seasons
    (rain anomaly above about +120%) give about −40 kg/ha through the anomaly feature. Mention the rainfall drift.
  - **Waterfalls:**
    - Hambantota Maha 2025/26 (highest yield): predicted 6,013 vs actual 6,542.
    - Mannar Yala 2025 (driest season): predicted 4,026 vs actual 4,578.
    - Mannar Yala 2024 (largest miss): predicted 4,882 vs actual 2,184. A collapse the inputs do not explain.
  - **Tie to the course (Unit 11):** efficiency (base value + Σφ = prediction, checked) and linearity (ensemble
    SHAP = weighted sum of the members' SHAP values).

## 6. Application and deployment

- **Streamlit app:**
  - Sidebar: district, season, harvest year, sown extent, rainfall, temperature, humidity, solar; a what-if
    rainfall control (−30% to +30%).
  - Output: big metric with the change against the last 5 seasons, estimated production (labelled as an upper
    estimate), official yield when published, history chart with the prediction marked, what-if bars, SHAP
    waterfall.
  - Model-info and About tabs.
- **Defaults:**
  - Observed weather for seasons NASA POWER has already covered.
  - The district's 1984–2019 average weather for future seasons.
  - The latest sown extent.
- **Engineering:** `st.cache_resource` for the model and `st.cache_data` for tables; input validation; a headless
  AppTest in `tests/test_app_utils.py`.
- **Deployment:**
  - Streamlit Community Cloud from the GitHub repo (`paddy rice yield/app/streamlit_app.py`, Python 3.12;
    `requirements.txt` has runtime packages only, and `app/requirements.txt` points to it).
  - Model committed (size in MB). Hugging Face Docker Space as a backup.
- **Screenshots:** the Predict tab with SHAP, and the Model info tab.

## 7. Limitations and future improvements

- **Limitations** (from the README and data card):
  - Coarse point weather, with duplicate cells.
  - The NASA POWER rainfall drift.
  - Fixed season windows.
  - No fertilizer, pest, variety or soil data.
  - Unforeseeable shocks.
  - Small data; Yala 2025 possibly preliminary.
  - Survey error in the target.
- **Future work:**
  - CHIRPS district-average rainfall and NDVI.
  - Prediction intervals (conformal).
  - Fertilizer availability features.
  - Automatic retraining when DCS publishes.
  - Monitoring of drift in the weather inputs.

## 8. References

- **Data:**
  - DCS Paddy Statistics
  - NASA POWER (required acknowledgement wording in the README)
  - FAO GIEWS briefs (3 Mar 2022, 27 Sep 2022, 16 Jun 2023)
- **Related work:** the 4 papers in the README.
- **Libraries:** scikit-learn, LightGBM, CatBoost, XGBoost, Optuna, SHAP (incl. TreeSHAP), Streamlit, pandas,
  NumPy, Plotly, Matplotlib.
