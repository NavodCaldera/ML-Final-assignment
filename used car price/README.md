# Is This Used Car Worth Buying?

**A tax-aware fair-value and deal checker for Sri Lanka's used car market**
CM3720 Machine Learning: individual final assignment.

| | |
|---|---|
| Live app | *link added after deployment* |
| Dataset (Kaggle / Hugging Face) | *link added after upload* |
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
riyasewana.com ──► scrape (polite, cached) ──► parse + scrub personal data ──► clean ──► duplicate groups
   (3 s delay, honest UA, robots.txt)            data/interim/ (local only)                    │
                                                                                               ▼
 gazette excise table ──► features: age, km/year, text flags (seller claims), excise estimate
                                                                                               │
                                     grouped 70 / 15 / 15 split by duplicate group ◄───────────┘
                                                        │
       baselines (median lookup, linear, tree) ◄────────┼────────► tuned CatBoost + monotonic LightGBM (Optuna,
                                                        │          grouped CV) ──► stacking / voting
                                                        ▼
                         choose on validation ──► score the test set once ──► quantile range (q10 / q50 / q90)
                                                        │
                                                        ▼
                         Streamlit app: range + verdict, SHAP "why this price", tax what-if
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
| validation | median_lookup (baseline) | 512,935 | 873,421 | 9.4% | 4.4% | 0.913 |
| validation | linear_regression (baseline) | 589,657 | 864,377 | 9.7% | 6.6% | 0.944 |
| validation | decision_tree (baseline) | 553,693 | 965,268 | 8.8% | 5.2% | 0.946 |
| validation | catboost | 473,384 | 688,999 | 7.9% | 4.8% | 0.959 |
| validation | lightgbm | 453,428 | 641,278 | 7.5% | 4.7% | 0.963 |
| validation | voting | 453,690 | 644,915 | 7.5% | 4.6% | 0.963 |
| validation | stacking | 455,655 | 648,763 | 7.6% | 4.7% | 0.962 |
| test | lightgbm (chosen) | 499,245 | 1,082,014 | 7.1% | 4.4% | 0.968 |
| other | test_segments / model / Allion | - | - | 5.6% | 4.1% | - |
| other | test_segments / model / Alto | - | - | 5.7% | 4.8% | - |
| other | test_segments / model / Aqua | - | - | 4.7% | 4.3% | - |
| other | test_segments / model / Axio | - | - | 6.4% | 3.8% | - |
| other | test_segments / model / Corolla | - | - | 15.4% | 9.3% | - |
| other | test_segments / model / Fit | - | - | 5.4% | 2.7% | - |
| other | test_segments / model / Grace | - | - | 2.0% | 2.0% | - |
| other | test_segments / model / Lancer | - | - | 22.5% | 15.3% | - |
| other | test_segments / model / Premio | - | - | 5.2% | 3.6% | - |
| other | test_segments / model / Prius | - | - | 15.9% | 13.0% | - |
| other | test_segments / model / Swift | - | - | 9.6% | 8.1% | - |
| other | test_segments / model / Vitz | - | - | 3.9% | 3.4% | - |
| other | test_segments / model / Wagon R | - | - | 4.3% | 3.2% | - |
| other | test_segments / fuel_type / diesel | - | - | 7.1% | 5.6% | - |
| other | test_segments / fuel_type / hybrid | - | - | 5.7% | 4.1% | - |
| other | test_segments / fuel_type / petrol | - | - | 7.8% | 4.4% | - |
| other | test_segments / price_band / < 5M | - | - | 16.7% | 9.5% | - |
| other | test_segments / price_band / 5-10M | - | - | 4.8% | 3.6% | - |
| other | test_segments / price_band / 10-20M | - | - | 5.6% | 3.8% | - |
| other | test_segments / price_band / >= 20M | - | - | 17.7% | 12.7% | - |

Price range (q10-q90) on the test set:

- coverage: 0.847
- mean_width_lkr: 1,816,215.232
- target: 0.800
- n_test: 425
- cqr_offset: 0.014
- coverage_before_cqr: 0.758
- mean_width_lkr_before_cqr: 1,597,726.913
- n_calibration: 425
- method: q10 / q90: LightGBM quantile objective (alpha 0.1 / 0.9, unconstrained: LightGBM forbids monotone constraints with it); q50: monotonic LightGBM (L2 on log price); tuned LightGBM settings; fitted on train; CQR offset from validation; coverage on test

Models are chosen on validation; the test set is scored once, after the choice. Generated by `python scripts/update_readme.py` from `models/metrics.json` and `models/metrics_baselines.json`.
<!-- results:end -->

## Setup and run

Python 3.12. From this folder (`cd "used car price"`):

```bash
python -m venv .venv && .venv\Scripts\activate     # or use the shared ..\.venv
pip install -r requirements-dev.txt                 # requirements.txt alone is enough to run the app

# Data (slow: about 3.5 hours at one request per 3 s; pages are cached, so reruns fetch nothing)
python -m src.data.scrape_riyasewana
python -m src.data.parse_listings
python -m src.data.build_dataset
python -m src.data.data_card

# Models, metrics and figures
python -m src.models.pipeline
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
