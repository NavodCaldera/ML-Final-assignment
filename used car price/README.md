# Is This Used Car Worth Buying?

**A tax-aware fair-value and deal checker for Sri Lanka's used car market**
CM3720 Machine Learning: individual final assignment.

| | |
|---|---|
| Live app | [https://ml-final-assignment-wxmeow9sb9xxrsszwhcnme.streamlit.app](https://ml-final-assignment-wxmeow9sb9xxrsszwhcnme.streamlit.app) |
| Published dataset | Kaggle: [https://www.kaggle.com/datasets/navodcaldera/sri-lanka-used-car-asking-prices-2026](https://www.kaggle.com/datasets/navodcaldera/sri-lanka-used-car-asking-prices-2026) · GitHub copy: [data/processed](https://github.com/NavodCaldera/ML-Final-assignment/tree/main/used%20car%20price/data/processed) (CSV, data card and tax table) |
| Data card | [DATA_CARD.md](DATA_CARD.md) |
| Repository | https://github.com/NavodCaldera/ML-Final-assignment/tree/main/used%20car%20price |

## The idea

Vehicle imports to Sri Lanka were suspended from 2020 and reopened in February 2025 under new excise rates, so
used car prices are high and hard to judge. Enter a used car's details and its asking price. The app:

1. estimates a **fair price range** (10th / 50th / 90th percentile) for that car,
2. gives a verdict: **Good deal / Fair / Overpriced / Suspiciously cheap**,
3. explains **why** the car is worth that much (SHAP),
4. shows how the car's value could move if **import excise** changed (a scenario based on the 2025 gazette rates).

## How it works

```
riyasewana.com + ikman.lk ──► scrape (polite, cached) ──► parse + scrub personal data ──► clean + model rules
   (robots.txt, honest UA, delay)       data/interim/ (local only)         (scope 2000+, D58-D61) ──► duplicate groups
                                                                                               ▼
 gazette excise table ──► features: age, km/year, generation, text flags (seller claims), excise estimate
                                                                                               │
                                     grouped 70 / 15 / 15 split by duplicate group ◄───────────┘
                                                        │
       baselines (median lookup, linear, tree) ◄────────┼────────► tuned CatBoost + monotonic LightGBM (Optuna,
                                                        │          grouped CV), voting, stacking
                                                        ▼
                         choose on validation ──► score the test set once ──► quantile range (q10 / q50 / q90)
                                                        │
                                                        ▼
                         Streamlit app (CatBoost q10 / q50 / q90): range + verdict, SHAP "why this price", tax what-if
```

The target is `log(asking price)`, so errors are relative. Decisions and their reasons are in
[docs/DECISIONS.md](docs/DECISIONS.md); the full plan is [docs/PLAN.md](docs/PLAN.md).

## Data

Used passenger car listings from [riyasewana.com](https://riyasewana.com) and [ikman.lk](https://ikman.lk) (credited as the sources). The scraper is
set up for the models in `src/config.py`; which of them the dataset actually covers, the collection dates, the record
count, the column dictionary, cleaning steps and limitations are all in [DATA_CARD.md](DATA_CARD.md), generated from
the data by `python -m src.data.data_card`. Only **structured facts** are published: no titles, descriptions,
photos, seller data or URLs. The excise table
and its gazette sources are in [data/reference/](data/reference/SOURCES.md).

## Results

<!-- results:start -->
| Split | Model | MAE (LKR) | RMSE (LKR) | MAPE | Median APE | R² (log price) |
|---|---|---|---|---|---|---|
| validation | median_lookup (baseline) | 522,906 | 1,198,136 | 6.4% | 4.1% | 0.893 |
| validation | linear_regression (baseline) | 533,104 | 806,968 | 6.9% | 5.2% | 0.943 |
| validation | decision_tree (baseline) | 451,140 | 733,549 | 5.8% | 4.4% | 0.955 |
| validation | catboost | 419,545 | 703,335 | 5.4% | 4.1% | 0.960 |
| validation | lightgbm | 433,061 | 725,071 | 5.6% | 4.2% | 0.958 |
| validation | voting | 420,938 | 706,802 | 5.4% | 4.2% | 0.960 |
| validation | stacking | 420,446 | 706,808 | 5.4% | 4.2% | 0.960 |
| test | catboost (chosen) | 394,075 | 824,639 | 5.1% | 3.6% | 0.957 |
| test | app_model | 397,673 | 834,818 | 5.1% | 3.6% | 0.956 |
| other | test_segments / model / Allion | - | - | 4.5% | 4.2% | - |
| other | test_segments / model / Alto | - | - | 4.0% | 2.5% | - |
| other | test_segments / model / Aqua | - | - | 5.0% | 3.6% | - |
| other | test_segments / model / Axio | - | - | 5.4% | 4.3% | - |
| other | test_segments / model / Corolla | - | - | 8.3% | 3.8% | - |
| other | test_segments / model / Fit | - | - | 5.6% | 4.7% | - |
| other | test_segments / model / Grace | - | - | 6.7% | 6.7% | - |
| other | test_segments / model / Lancer | - | - | 6.8% | 4.6% | - |
| other | test_segments / model / Premio | - | - | 3.9% | 3.4% | - |
| other | test_segments / model / Prius | - | - | 6.0% | 4.3% | - |
| other | test_segments / model / Swift | - | - | 5.5% | 3.8% | - |
| other | test_segments / model / Vitz | - | - | 4.0% | 3.2% | - |
| other | test_segments / model / Wagon R | - | - | 4.6% | 3.5% | - |
| other | test_segments / fuel_type / diesel | - | - | 9.6% | 9.9% | - |
| other | test_segments / fuel_type / hybrid | - | - | 5.2% | 4.0% | - |
| other | test_segments / fuel_type / petrol | - | - | 4.9% | 3.3% | - |
| other | test_segments / price_band / < 5M | - | - | 5.9% | 3.2% | - |
| other | test_segments / price_band / 5-10M | - | - | 4.7% | 3.6% | - |
| other | test_segments / price_band / 10-20M | - | - | 5.2% | 4.5% | - |
| other | test_segments / price_band / >= 20M | - | - | 19.0% | 3.4% | - |
| other | test_without_flagged_prices | 366,900 | 541,996 | 4.9% | 3.6% | 0.962 |

Price range (q10-q90) on the test set:

- coverage: 0.819
- mean_width_lkr: 1,386,275.368
- target: 0.800
- n_test: 846
- cqr_offset: 0.016
- coverage_before_cqr: 0.729
- mean_width_lkr_before_cqr: 1,060,554.395
- n_calibration: 850
- coverage_global_offset: 0.823
- mean_width_lkr_global_offset: 1,297,934.215
- family: catboost
- method: q10 / q90: CatBoost quantile loss (alpha 0.1 / 0.9), tuned CatBoost settings, fitted on train; q50: the chosen CatBoost (final_model.joblib, train + validation, D66); CQR offset per car model (Mondrian, D53; global offset for models with < 40 validation cars) from validation; coverage on test

Models are chosen on validation; the test set is scored once, after the choice. Generated by `python scripts/update_readme.py` from `models/metrics.json` and `models/metrics_baselines.json`.
<!-- results:end -->

## Setup and run

Python 3.12. From this folder (`cd "used car price"`):

```bash
python -m venv .venv && .venv\Scripts\activate     # or use the shared ..\.venv
pip install -r requirements-dev.txt                 # requirements.txt alone is enough to run the app

# Reproduce everything from the published dataset (about 30 min, mostly Optuna tuning):
bash scripts/rerun_all.sh --from-dataset

# Or step by step. Data (needs the scraped pages; slow and polite, pages are cached):
python -m src.data.scrape_riyasewana
python -m src.data.scrape_ikman
python -m src.data.parse_listings
python -m src.data.build_dataset          # cleaning, model rules (D58-D61), duplicates, split
python -m src.data.data_card

# Models, metrics and figures
python -m src.models.pipeline
python scripts/app_model_score.py
python scripts/update_readme.py

# App
streamlit run app/streamlit_app.py

# Checks
ruff check .
pytest -q
```

Deployment, dataset publishing and the submission ZIP: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limitations

- Prices are **asking prices**, not sale prices.
- Text flags are unverified seller claims; accidents are only captured as "claims accident-free".
- The excise estimate covers excise for an equivalent import today, not every tax or fee.
- The tax what-if shows associations learned across cars, not a proven causal effect.
- One scrape snapshot: no long time series, so the model must be retrained as the market moves.
- Paint and interior condition need photos, which are out of scope (future work: an image model).
- Only the car models covered by the crawl (see the data card); motorbikes, three-wheelers and commercial vehicles are future work.

## Credits

- Listings: [riyasewana.com](https://riyasewana.com) and [ikman.lk](https://ikman.lk). Takedown requests: open an issue on this repository.
- Excise rates: Gazette Extraordinary 2418/43, 2421/42 and 2434/04 (2025), [documents.gov.lk](https://www.documents.gov.lk).
- Body types: Wikipedia model pages (linked in `data/reference/model_specs.csv`).
- Libraries: scikit-learn, CatBoost, LightGBM, Optuna, SHAP, Streamlit, pandas, BeautifulSoup.

Code: MIT licence ([LICENSE](LICENSE)). Dataset: CC BY-NC-SA 4.0 (see the data card).
