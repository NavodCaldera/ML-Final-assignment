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

Used passenger car listings from [riyasewana.com](https://riyasewana.com) (credited as the source). The scraper is
set up for the models in `src/config.py`; which of them the dataset actually covers, the collection dates, the record
count, the column dictionary, cleaning steps and limitations are all in [DATA_CARD.md](DATA_CARD.md), generated from
the data by `python -m src.data.data_card`. Only **structured facts** are published: no titles, descriptions,
photos, seller data or URLs. The excise table
and its gazette sources are in [data/reference/](data/reference/SOURCES.md).

## Results

<!-- results:start -->
_Results pending: train the models (`python -m src.models.pipeline`), then run `python scripts/update_readme.py`._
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

- Listings: [riyasewana.com](https://riyasewana.com). Takedown requests: open an issue on this repository.
- Excise rates: Gazette Extraordinary 2418/43, 2421/42 and 2434/04 (2025), [documents.gov.lk](https://www.documents.gov.lk).
- Body types: Wikipedia model pages (linked in `data/reference/model_specs.csv`).
- Libraries: scikit-learn, CatBoost, LightGBM, Optuna, SHAP, Streamlit, pandas, BeautifulSoup.

Code: MIT licence ([LICENSE](LICENSE)). Dataset: CC BY-NC-SA 4.0 (see the data card).
