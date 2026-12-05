# Project Plan: Is This Used Car Worth Buying?

CM3720 Machine Learning, individual final assignment. Planned on 5 Dec 2026. The course deadline is close (the paddy
plan lists 6 December 2026), so every item is marked **core** (must ship) or **stretch** (only after the deployed app
works).

## 1. Goal

For a used passenger car listed for sale in Sri Lanka, estimate its **fair market price range** and tell the buyer
whether the **asking price is worth it**. Show what drives the price, and how a change in import excise would move it.

**Target:** `log(price_lkr)`, the asking price on the listing. Models predict the log; the app shows rupees.

**Why log:** prices span about Rs. 2M to Rs. 60M and errors scale with price. A log target turns the error into a
percentage and stops expensive cars from dominating the squared error.

## 2. How the brief's requirements are met

| Requirement | How it is met |
|---|---|
| Local Sri Lankan dataset | Used car listings scraped from riyasewana.com (primary) and ikman.lk (secondary), joined with gazette excise rates and CBSL exchange rates |
| Publish dataset + data card | `data/processed/used_cars_lk.csv` + `DATA_CARD.md` + `data/reference/tax_table.csv`, on Kaggle and/or Hugging Face (ask the user first) |
| Complex model, simple baselines | CatBoost and LightGBM (monotonic constraints), stacking or voting of the two; baselines are a median-by-model-and-year lookup, linear regression and one decision tree |
| Tuning documented | Optuna with grouped k-fold CV; search spaces, best parameters and tuning plots saved |
| Metrics vs baseline | MAE (LKR), RMSE, MAPE, median APE and R² on held-out data, plus interval coverage |
| Application | Streamlit: fair range + verdict, SHAP "why this price", tax what-if |
| Public deployment | Streamlit Community Cloud (Hugging Face Spaces as backup), as for the paddy project |
| GitHub repo | This folder: code, requirements, README, small regular commits |

## 3. Scope

**Included:** used passenger cars (hatchbacks, sedans, station wagons, small SUVs and crossovers) in petrol, hybrid
and electric versions, limited to about **20 frequently listed models** so that each model has enough rows.

Starting list. Adjust it to what the scrape actually returns and record the final list in DECISIONS:

| Make | Models |
|---|---|
| Toyota | Vitz, Aqua, Axio, Premio, Allion, Prius, Corolla, C-HR, Yaris, Raize |
| Honda | Fit, Grace, Vezel, Civic |
| Suzuki | Wagon R, Alto, Swift, Every (passenger only) |
| Nissan | Leaf, X-Trail |
| Others | Add a model only if it has at least about 80 listings |

**Excluded:** motorbikes, three-wheelers, vans, lorries, buses, double cabs and large luxury cars. They have different
tax structures and buyers. Mention them as future work.

**Why this segment:** it is where most middle-class buyers are, it was the segment hit hardest by the 2020–2025
import ban, and its excise depends on engine cc or motor kW, fuel type and age, all of which appear in a listing.

## 4. Data sources

| Source | What | Core / stretch |
|---|---|---|
| riyasewana.com car listings | make, model, year of manufacture, mileage, engine cc, fuel, transmission, condition / registration, district, price, title, description, posting date | core |
| ikman.lk Vehicles → Cars | the same fields, plus a condition field (brand new / reconditioned / used) | stretch: second source, remove duplicates across sites |
| Gazette Extraordinary No. 2418/43 (10 Jan 2025), documents.gov.lk | excise duty schedule for motor vehicles, effective 11 Jan 2025 | core |
| Gazette Extraordinary No. 2421/42 (31 Jan 2025) | excise schedule for HS 87.03, including the per-kW rates for electric vehicles | core |
| Gazette Extraordinary No. 2421/44 (31 Jan 2025) | the order lifting the vehicle import suspension (regime date) | core (context, date only) |
| Sri Lanka Customs tariff | customs duty on cars, 30% of CIF (20% plus a 50% surcharge) from Feb 2025 | stretch |
| CBSL exchange rates (cbsl.gov.lk) | USD/LKR and JPY/LKR on the scrape dates | stretch |
| Manufacturer spec sheets / Wikipedia | fill in missing cc, EV motor kW, body type | core (only as a small lookup table, with sources) |
| Wayback Machine snapshots of listings from the ban years | older listing pages for a ban vs reopened comparison | stretch / future work |

Before scraping, check robots.txt and the terms (CLAUDE.md, hard rule 2). Record in DECISIONS what was checked and
when.

## 5. Dataset schema (`data/processed/used_cars_lk.csv`)

| Column | Type | Notes |
|---|---|---|
| `listing_id` | str | SHA-256 of source + source ID (no raw URLs if the user prefers) |
| `source` | cat | riyasewana / ikman |
| `scraped_at`, `posted_at` | date | |
| `make`, `model`, `trim` | cat | `trim` extracted from the title with a per-model regex (e.g. Axio **G**, Premio **EX**, Aqua **S**); unknown → "unspecified" |
| `body_type` | cat | from the lookup table |
| `yom` | int | year of manufacture |
| `yor` | int / null | year of first registration in Sri Lanka, if given |
| `registration_status` | cat | registered / unregistered (recondition) / unknown |
| `mileage_km` | int | parsed from "45,000 km"; null if missing or impossible |
| `engine_cc` | int / null | null for EVs |
| `motor_kw` | float / null | EVs (and hybrids if known) from the lookup table |
| `fuel_type` | cat | petrol / hybrid / electric / diesel |
| `transmission` | cat | auto / manual / CVT / unknown |
| `colour` | cat / null | where given |
| `district` | cat | 25 districts |
| `seller_type` | cat | dealer / private / unknown (from field or keywords) |
| `price_lkr` | int | parsed from "Rs. 7,250,000" / "72.5 lakhs" / "7.25M"; "negotiable" kept as a flag |
| `is_negotiable` | bool | |
| `description_clean` | str | description with phone numbers / emails / URLs removed |
| text flags | bool / int | see section 6, tier 2 |
| `excise_estimate_lkr` | int | see section 6, tier 3 |
| `dup_group` | int | duplicate-cluster ID used for the grouped split |

## 6. Features, in three tiers (also used for the ablation study)

**Tier 1, structured (core):** `age = scrape_year − yom`, `years_since_registration`, `mileage_km`,
`km_per_year`, `engine_cc`, `motor_kw`, `fuel_type`, `transmission`, `make`, `model`, `trim`, `body_type`,
`registration_status`, `district`, `seller_type`, `colour` (keep only if the ablation shows it helps).

**Tier 2, mined from the listing text (core, simple regex in `src/features/text_flags.py`):**

| Flag | Example patterns (English + common Singlish spellings) |
|---|---|
| `one_owner` / `owners_n` | "1st owner", "first owner", "one owner", "single owner", "2nd owner" |
| `agent_maintained` | "agent maintained", "company maintained", "full service records", "service records available" |
| `accident_free_claim` | "accident free", "non accident", "no accidents" |
| `leased` | "leased", "lease balance", "lease settle" |
| `modified` | "modified", "body kit", "lowered", "aftermarket" |
| `good_condition_claim` | "mint condition", "excellent condition", "brand new condition" |

All tier 2 flags are **unverified seller claims**, and sellers do not report accidents, so `accident_free_claim`
only says "claims accident-free". Put this in the data card. Keep the keyword lists in one config file and test them.

**Tier 3, market and policy (core: excise; stretch: the rest):**

- `excise_estimate_lkr`: the excise an equivalent car would pay if imported today, from `data/reference/tax_table.csv`.
  - Build the table **by hand from the gazette PDFs**, one row per band. Columns: `fuel_type`, `age_band`,
    `capacity_unit` (cc or kW), `band_min`, `band_max`, `rate_lkr_per_unit`, `gazette_no`, `page`, `status` (verified
    or needs_check).
  - The ICE estimate is `rate × engine_cc`; the EV estimate is `rate × motor_kw`. Where the gazette gives two rates,
    it says the higher resulting amount applies, so implement that rule if it appears for these headings.
  - Never guess a rate (CLAUDE.md hard rule 1).
- `customs_estimate_lkr` (stretch): 30% of an estimated CIF. Only if a defensible CIF proxy exists (e.g. typical Japan
  export prices converted at the CBSL rate). Otherwise leave it out and say so.
- `listings_same_model_week` (stretch): the number of listings of the same model in the same scrape week, as a
  measure of supply.

## 7. Cleaning, duplicates and splits

1. Parse and validate every field; drop rows with no price, model or year. Keep a `drop_reasons` count in
   `reports/cleaning_summary.json`.
2. Remove impossible values (price < Rs. 500k or > Rs. 150M for these models, mileage > 500,000 km, yom in the
   future) and log them. Never silently cap.
3. **Duplicates.** The same car is reposted, or listed on both sites. Build a fingerprint
   (make, model, yom, mileage rounded to 1,000 km, price rounded to Rs. 50k, district) and join near-identical
   descriptions (e.g. TF-IDF cosine > 0.9). Assign `dup_group`. Keep the latest listing of each group for training.
   Report how many were removed, and the score **with and without** removing them (the leakage check).
4. **Split.** One scrape snapshot cannot support a real time split.
   - **Core:** a grouped split by `dup_group`: 70% train / 15% validation / 15% test, stratified by model as far as
     possible. Tuning uses grouped 5-fold CV inside train.
   - **Stretch:** if listings from later dates are collected, keep the newest days as an extra temporal test, and
     use them for the market-shift check (section 10).

## 8. Models

| Step | Model | Notes | Core / stretch |
|---|---|---|---|
| Baseline 0 | Median log price by (model, yom) from train | the "rule of thumb" a buyer would use | core |
| Baseline 1 | Linear regression on log price, one-hot categoricals | required simple baseline | core |
| Baseline 2 | One decision tree (depth tuned lightly) | required simple baseline | core |
| Main A | **CatBoost** | native categoricals (model, trim, district); log-price RMSE loss | core |
| Main B | **LightGBM** with **monotonic constraints**: price increases with `excise_estimate_lkr` and `yom`, decreases with `mileage_km` and `age` | the constraints keep the tax what-if sensible | core |
| Ensemble | Stacking (RidgeCV meta-model on out-of-fold predictions, non-negative weights) or voting of A and B; choose on validation | meets the brief's ensemble options | core |
| Range | LightGBM quantile objective at α = 0.10 / 0.50 / 0.90, then **conformalised quantile regression (CQR)**, calibrated on validation so that the 80% range really covers about 80% | gives the price range | core (quantiles), stretch (CQR) |

**Tuning:** Optuna, about 40–60 trials per model, scored by grouped 5-fold CV RMSE on log price. Save the best
parameters to `models/tuning_results.json` and the history and importance plots to `reports/figures/`. Training
always reads the saved parameters, so the result is reproducible.

**Model choice:** the lowest validation RMSE on log price among the main models and ensembles, never a baseline.
Refit on train + validation, then score the test set once.

## 9. Evaluation

- **Metrics** on validation and test, back in rupees: MAE (LKR), RMSE (LKR), MAPE, median APE, R² (on log price).
- **Per-segment errors:** by make/model, by fuel type, and by price band.
- **Ablation table:** tier 1 only → tier 1+2 → tier 1+2+3. Same model and settings, CV on train. This is the evidence
  for the "tax-aware" claim. Report it honestly even if tier 3 does not help.
- **Leakage check:** test score with vs without duplicate removal.
- **Interval coverage:** the share of test prices inside the 80% range, and its average width.
- **SHAP:** a global bar and beeswarm; local waterfalls for a typical car, a big underestimate and a big overestimate;
  a dependence plot for `excise_estimate_lkr`.

## 10. The app (`app/streamlit_app.py`)

Inputs use dropdowns built from the training data (make → model → trim), with sliders and number fields for year,
mileage and asking price, and an optional "paste the listing description" box that runs the tier 2 keyword parser.

1. **Worth buying?** (core)
   - Shows the fair range (q10–q90) and the median.
   - Shows the asking price on the same scale.
   - Gives a verdict from `src/app_logic/verdict.py`. The thresholds are configurable and recorded in DECISIONS:
     - asking < 0.8 × q10 → **Suspiciously cheap** (check accident history, documents, lease balance)
     - 0.8 × q10 ≤ asking < q10 → **Good deal**
     - q10 ≤ asking ≤ q90 → **Fair** (say whether it is below or above the median)
     - asking > q90 → **Overpriced**
2. **Why this price** (core): a SHAP waterfall in plain words ("2018 model: +Rs. 400k").
3. **Tax what-if** (core if the tier 3 feature is used):
   - Scale the excise rate for the car's band (−30% to +50%), recompute `excise_estimate_lkr`, predict again, and
     show the change in fair value with a range.
   - Shows a caption: *"Scenario estimate: the model learns how prices relate to tax across cars. It is not a proven
     causal effect."*
4. **Market monitor** (stretch): weekly median error on newly scraped listings, with a warning when it drifts
   beyond a set threshold (e.g. 2× the validation MAPE).
5. **About:** data sources, limitations, links to the dataset and the repo.

Keep `requirements.txt` small so the deployment builds fast. Commit the trained model (`models/final_model.joblib`)
if it stays under about 50 MB.

## 11. Folder layout (mirror `paddy rice yield/`)

```
used car price/
  CLAUDE.md  AGENTS.md  README.md  DATA_CARD.md  LICENSE
  pyproject.toml  requirements.txt  requirements-dev.txt  packages.txt  .gitignore
  app/            streamlit_app.py, utils.py
  data/raw/       riyasewana/, ikman/ (cached HTML + manifest.json; ask the user before committing large raw files)
  data/reference/ tax_table.csv, model_specs.csv (with source columns)
  data/interim/   parsed_listings.csv
  data/processed/ used_cars_lk.csv
  docs/           PLAN.md, DECISIONS.md, RELATED_WORK.md, DEPLOYMENT.md
  models/         final_model.joblib, metrics*.json, tuning_results.json, feature_list.json
  notebooks/      01_eda.ipynb
  reports/        figures/, results.md, cleaning_summary.json
  src/data/       scrape_riyasewana.py, scrape_ikman.py, parse_listings.py, dedupe.py, build_dataset.py,
                  validate.py, package_dataset.py
  src/features/   text_flags.py, tax.py, build_features.py
  src/models/     baselines.py, tune.py, train.py, intervals.py, evaluate.py, ablation.py
  src/explain/    shap_analysis.py
  src/app_logic/  verdict.py, what_if.py
  tests/          test_parse.py, test_text_flags.py, test_tax.py, test_dedupe.py, test_verdict.py, test_what_if.py
  scripts/        make_zip.py
```

## 12. Phases (do them in order and commit at the end of each step)

| # | Phase | Core / stretch | Done when |
|---|---|---|---|
| 0 | Setup: folder skeleton, pyproject, requirements, .gitignore, README stub | core | `ruff` and `pytest` run (with zero tests) |
| 1 | robots.txt / terms check, then the riyasewana scraper with cache and rate limit, for the chosen models | core | a few thousand raw listings cached, manifest written, the check recorded in DECISIONS |
| 2 | Parser + validation + PII scrub | core | `parsed_listings.csv`, unit tests for the price, mileage and cc parsers |
| 3 | Tax table from the gazettes + `model_specs.csv` | core | every row has a gazette number and page, or `needs_check`; `test_tax.py` passes |
| 4 | Duplicates, features (tiers 1–3), final dataset, data card | core | `used_cars_lk.csv`, `DATA_CARD.md`, cleaning summary |
| 5 | EDA notebook (price vs age/mileage, by fuel, by model, excise vs price) | core | figures saved |
| 6 | Baselines | core | `metrics_baselines.json` |
| 7 | Optuna tuning: CatBoost, LightGBM (monotonic) | core | `tuning_results.json`, plots |
| 8 | Ensemble, model choice, one test score, ablation, leakage check | core | `metrics.json`, `reports/results.md` |
| 9 | Quantile models (+ CQR) and the coverage check | core / stretch | coverage reported |
| 10 | SHAP | core | figures + `reports/shap_notes.md` |
| 11 | Streamlit app + tests for verdict and what-if | core | runs locally and headless |
| 12 | Deployment (ask the user first), README links | core | the public link works |
| 13 | ikman second source, CBSL / customs features, market monitor, weekly rescrape | stretch | — |
| 14 | Report outline, slides outline, submission ZIP | core | `scripts/make_zip.py` builds the ZIP |

## 13. Limitations to state in the README and report

- Prices are **asking prices**, not sale prices.
- Tier 2 flags are unverified seller claims; accidents are only captured as "claims accident-free".
- The excise estimate covers excise (and customs, if built) for an equivalent new import, not every tax or fee.
- The tax what-if shows associations learned across cars, not a proven causal effect.
- A single scrape snapshot: no long time series, so the model must be retrained as the market moves.
- Paint and interior condition need photos, which are out of scope (future work: an image model).
- Only about 20 car models; motorbikes, three-wheelers and commercial vehicles are future work.
