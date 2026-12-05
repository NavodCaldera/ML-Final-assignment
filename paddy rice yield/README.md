# PaddyCast LK

**Explainable district-level paddy yield prediction for Sri Lanka with tuned tree ensembles**
CM3720 Machine Learning: individual final assignment.

| | |
|---|---|
| Live app | *link added after deployment (steps in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md))* |
| Dataset (Kaggle) | *link added after upload* |
| Dataset (Hugging Face) | *link added after upload* |
| Data card | [DATA_CARD.md](DATA_CARD.md) |
| Decisions and reasons | [docs/DECISIONS.md](docs/DECISIONS.md) |

## The problem

Rice is Sri Lanka's staple food. Paddy is grown in two seasons: **Maha**, the main season (about October to March,
watered by the north-east monsoon), and **Yala** (about April to September). The Department of Census and Statistics
(DCS) publishes the official average yield of every district some months after each harvest. PaddyCast LK predicts
that yield (kg per hectare) **for a district and season**, from information available by harvest time:

- the season's weather,
- the sown extent and how much of it is irrigated,
- the district's past yields.

An early estimate that also explains itself helps with food-security and import planning, and shows which districts
are likely to have a poor harvest. The cost of a surprise shortfall was clear in Maha 2021/22: after the 2021
agrochemical import ban, the national yield in Maha 2021/22 was 37% below Maha 2020/21 (2,831 vs 4,505 kg/ha:
DCS district yields weighted by harvested extent).

The target is **yield per hectare, not total production**. Production mostly follows the area planted, so it would
give a high R² without saying much about how well the crop did.

## How it works

```mermaid
flowchart LR
    DCS["DCS paddy statistics<br/>8 Excel workbooks"] --> P["fetch_dcs.py<br/>parse, harmonise, check"]
    NASA["NASA POWER monthly API<br/>one point per district"] --> W["fetch_weather.py<br/>Maha / Yala windows"]
    P --> B["build_dataset.py<br/>lags, irrigation mix, weather"]
    W --> B
    B --> CSV[("paddy_district_season.csv<br/>Kaggle + Hugging Face")]
    CSV --> T["tune.py<br/>Optuna, year folds"]
    T --> TR["train.py<br/>baselines, voting, stacking"]
    TR --> M[("final_model.joblib")]
    M --> S["shap_analysis.py<br/>global + local SHAP"]
    M --> APP["Streamlit app<br/>predict, explain, what-if"]
```

1. **Data** (`src/data/`). The DCS workbooks give sown extent (major / minor irrigation, rainfed), harvested extent,
   production and average yield for 25 districts × 2 seasons since 1979. NASA POWER gives monthly rainfall,
   temperature, humidity, solar radiation and wind at one point per district. They are merged into one row per
   district and season, with features that use only earlier seasons (last year's yield, the 3-season average) and the
   weather inside the season window. The details and every limitation are in [DATA_CARD.md](DATA_CARD.md).
2. **Split by time, never shuffled.**

   | Part | Years (harvest year) | Rows | Used for |
   |---|---|---|---|
   | Train | 1984–2013 | 1,422 | fitting, tuning (expanding-window year folds) |
   | Validation | 2014–2019 | 294 | choosing the model |
   | Test | 2020–2026 | 319 | one final score |
3. **Models** (`src/models/`).
   - Baselines: naive (same season last year), linear regression and one decision tree.
   - Four tree models tuned with Optuna: LightGBM, CatBoost, XGBoost and Random Forest.
   - Ensembles of the four: voting (equal and CV-weighted) and **stacking**. Stacking uses a RidgeCV meta-model
     trained on out-of-fold predictions from *year* folds, so no model ever learns from the future.
   - The model with the lowest validation RMSE is refitted on 1984–2019 and scored once on the test years.
4. **Explanations** (`src/explain/`). SHAP values for the ensemble are exact: every member's TreeSHAP values,
   weighted by the meta-model (the linearity axiom). The code checks that base value + Σ SHAP = prediction.
5. **App** (`app/`). Pick a district, season and year. The inputs are pre-filled with that season's observed
   weather (or the district's typical weather for a future season), and you can change rainfall, temperature,
   humidity, solar radiation and sown extent. The app shows:
   - the predicted yield and an estimated production,
   - the district's history,
   - a ±30% rainfall what-if,
   - a SHAP chart of what drove the prediction.

## Results

Every number below is on years the models did not see while fitting. RMSE and MAE are in kg/ha. The validation
years (2014–2019) chose the model; the test years (2020–2026) were scored once, after the choice. The full tables
are in [reports/results.md](reports/results.md).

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

![Test RMSE of every model](reports/figures/model_comparison_test.png)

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

## What drives the predictions (SHAP)

![Mean absolute SHAP value per feature on the test years](reports/figures/shap_bar.png)

The SHAP values are exact for the ensemble and add up to each prediction (`reports/shap_notes.md`). On the test
years:

- **Past yields** make up about half of the model's total effect (51%). The 3-season average alone moves a
  prediction by about 400 kg/ha on average.
- **The year trend** comes next (20%). The model learned that yields rose over the decades. Trees cannot
  extrapolate, so in the test years they hold the trend near its 2019 level.
- **Irrigation and planting** make up 11%. A larger share under major irrigation means a higher prediction.
- **Weather** adds 14% in total, mostly as small corrections. Heavy rain in the middle of the season (months 3–4)
  lowers predictions by up to about 200 kg/ha. Read the rain effects with care, because of the NASA POWER rainfall
  drift.
- **A miss the inputs cannot explain:**
  - Mannar Yala 2024 was predicted at 4,882 kg/ha from strong recent yields, but the official yield was 2,184.
  - Nothing in the inputs signalled the fall (`reports/figures/shap_waterfall_largest_miss.png`).
  - The fertilizer crisis is the same kind of blind spot.

## Setup and run

Python 3.12. The project is the `paddy rice yield/` folder of the repository, and every command below runs from inside
that folder:

```bash
git clone https://github.com/NavodCaldera/ML-Final-assignment.git
cd "ML-Final-assignment/paddy rice yield"
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS / Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Every stage is one command, run from the project folder:

```bash
# 1. Data: uses the raw files in data/raw/ (add --force to download them again)
python -m src.data.fetch_dcs
python -m src.data.fetch_weather
python -m src.data.build_dataset
python -m src.data.validate
python -m src.data.package_dataset      # builds dist/kaggle and dist/huggingface for upload

# 2. Models
python -m src.models.baselines          # baselines only (quick)
python -m src.models.tune               # Optuna, about 20 minutes on a 16-core PC
python -m src.models.train              # all models, choose on validation, test once, save the final model

# 3. Explanations
python -m src.explain.shap_analysis

# 4. App
streamlit run app/streamlit_app.py

# Checks
ruff check .
pytest
```

`requirements.txt` holds only what the app needs (it is what the deployment installs). `requirements-dev.txt` adds
the tools for rebuilding the data, tuning, notebooks and tests.

## Deployment

The app is set up for **Streamlit Community Cloud** from this repository (main file
`paddy rice yield/app/streamlit_app.py`, Python 3.12). The trained model, its metrics and the small reference tables
are committed, so the app needs no training at start-up. Community Cloud looks for the Python requirements only next
to the main file or at the repository root, so `app/requirements.txt` points to this folder's `requirements.txt`.
A Docker set-up for a Hugging Face Space is in `deploy/huggingface/` as a backup (`python scripts/prepare_hf_space.py`
assembles it). Step-by-step instructions for both, and for publishing the dataset, are in
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Project layout

```
src/config.py        districts, coordinates, agro-zones, season windows, split years, paths
src/data/            download + parse DCS tables and NASA POWER weather, build, validate and package the dataset
src/models/          features and pipelines, baselines, Optuna tuning, ensembles, training, evaluation
src/explain/         SHAP analysis
app/                 Streamlit app and its helpers
data/raw/            source files exactly as downloaded (with manifests)
data/interim/        parsed DCS table, monthly and seasonal weather
data/processed/      the published dataset
models/              final model, feature list, tuning results, metrics, predictions
notebooks/           exploratory data analysis
reports/             figures, results, SHAP notes, report and slides outlines
tests/               pytest checks (parsing, dataset rules, features, app)
docs/                plan, decision log, course notes
deploy/, scripts/    Hugging Face Space files, source ZIP script
```

## Limitations

- **Coarse weather.** There is one NASA POWER grid point per district (about 0.5°). Six pairs of neighbouring
  districts share a grid cell, so they get the same weather.
- **Fixed season windows.** Maha is always October–March and Yala April–September, while planting dates vary by
  district and year.
- **Missing drivers.** The data has no fertilizer use, pests and diseases, rice varieties or soil. The 2021–22
  fertilizer crisis had no example in the training years, so no model could learn it (see the results without those
  seasons).
- **Small data.** About 1,700 rows for train + validation. The stacking meta-model learns from six years of
  out-of-fold predictions.
- **Unpublished seasons.** For seasons DCS has not published, the app assumes the latest known irrigation mix and
  last season's sown extent (you can change the extent).
- **Survey-based target.** DCS yields are estimates from crop-cutting surveys, with their own error. Some wartime
  seasons are missing.
- **Mismatched production figures in the source.** In 22 Maha seasons the DCS production workbook prints the
  district figures against the wrong district names. Production is kept as published, flagged by
  `production_reliable`, and never used by the model (DATA_CARD limitation 7).

## Future work

- District-average rainfall from CHIRPS and satellite vegetation indices (NDVI / EVI) instead of single grid points.
- Prediction intervals (for example conformal prediction), so the app shows a range and not just one number.
- Fertilizer availability or price, and the planting dates DCS reports, as features.
- Automatic retraining when DCS publishes a new season.

## Related work

- Senevirathne and Premasiri (2025). *AI Driven Paddy Yield Forecasting Using Open Satellite Data, Weather
  APIs and Historical Data for Sri Lankan Agro Zones.* MDPI IECAG 2025 (poster). https://sciforum.net/paper/28336
- Senarathna and Dilpriya. *Deep Learning Based District Level Paddy Production Forecasting.* IEEE.
  https://ieeexplore.ieee.org/abstract/document/11453891
- *Rice yield prediction in Sri Lanka using weather-based, feature-engineered machine learning.* Discover Applied
  Sciences, Springer. https://link.springer.com/article/10.1007/s42452-024-06300-7
- Ekanayake, P. et al. (2021). *Machine learning modelling of the relationship between weather and paddy yield in
  Sri Lanka.* Journal of Mathematics. https://doi.org/10.1155/2021/9941899

What this project adds:

1. It predicts **yield per hectare**, not total production.
2. It uses **strict time-based evaluation** with no random shuffling.
3. It compares **tuned stacking and voting ensembles** against naive, linear regression and decision tree baselines.
4. It gives **exact SHAP explanations** of the ensemble.
5. It is a **public app** anyone can use.

## Data sources and libraries

- **Data:**
  - Department of Census and Statistics, Sri Lanka, *Paddy Statistics*: https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics
  - NASA POWER: these data were obtained from the NASA Langley Research Center (LaRC) POWER Project, funded
    through the NASA Earth Science / Applied Science Program (https://power.larc.nasa.gov).
  - FAO GIEWS country briefs on Sri Lanka (3 Mar 2022, 27 Sep 2022, 16 Jun 2023), used for the
    fertilizer-crisis seasons: https://www.fao.org/giews/countrybrief/country.jsp?code=LKA
- **Libraries:**
  - pandas, NumPy, scikit-learn (Pedregosa et al., 2011)
  - LightGBM (Ke et al., 2017), CatBoost (Prokhorenkova et al., 2018), XGBoost (Chen and Guestrin, 2016)
  - Optuna (Akiba et al., 2019), SHAP (Lundberg and Lee, 2017; TreeSHAP: Lundberg et al., 2020)
  - Streamlit, Plotly, Matplotlib, joblib, requests, openpyxl, pyarrow, pytest, Ruff
  - Jupyter (nbformat, nbclient, ipykernel) to run the EDA notebook
  - Kaggle API and Hugging Face Hub CLI to publish the dataset; Streamlit Community Cloud and Hugging Face Spaces
    (Docker) to host the app

## Licence and author

- **Code:** MIT ([LICENSE](LICENSE)).
- **Compiled dataset:** CC BY 4.0, crediting DCS and NASA POWER as the original sources (see
  [DATA_CARD.md](DATA_CARD.md)).
- **Author:** NavodCaldera (GitHub), for CM3720 Machine Learning, 2026.
