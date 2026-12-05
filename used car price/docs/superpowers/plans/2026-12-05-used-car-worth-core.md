# Used Car Worth: Core Build Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the core path of "Is This Used Car Worth Buying?" end to end (scrape → dataset → baselines → tuned
CatBoost / LightGBM + ensemble → intervals → SHAP → Streamlit app → deployment-ready) before the 6 Dec 2026 deadline.

**Architecture:** One polite, cached riyasewana scrape feeds a parser and cleaner that write one facts-only dataset with
a grouped train / validation / test split. Training scripts read only that file plus `models/tuning_results.json`, and
write models and JSON metrics. The Streamlit app reads only `models/` and `data/reference/`.

**Tech Stack:** Python 3.12 (shared `../.venv`, made with uv: use `uv pip` or `python -m`), requests, BeautifulSoup
(`beautifulsoup4`, to add), pdfplumber, pandas, scikit-learn, CatBoost, LightGBM, Optuna, SHAP, Streamlit, pytest, ruff.

**Spec:** `used car price/CLAUDE.md`, `docs/PLAN.md`, `docs/DECISIONS.md` (D1–D9), and the course brief. Executors
read the spec first; this plan only adds the decisions made on 5 Dec 2026 (below) and the task breakdown.

## Facts found while planning (5 Dec 2026)

- **robots.txt** (riyasewana): `User-agent: *  Allow: /`, disallowing only `/vehicle_more.php`, `/login.php?`,
  `/add-favorite.php`, `/get-phone.php`, `/get-price-range.php`, `/sug.php`. The scraper never requests those.
- **Terms** (riyasewana, and ikman too): "No material may be copied, reproduced, republished, stored, posted, or
  distributed without written permission." Nothing about bots. **The user decided:** scrape riyasewana for coursework,
  publish **structured facts only** (no titles, descriptions, photos or seller data), credit the source, add a
  takedown note, and record the terms risk in DECISIONS and the data card.
- **Volume:** 12,661 listings across 19 models (window shown by the site: Mar–Dec 2026). SUV models live under
  `/search/suvs/...`, cars under `/search/cars/...`. Leaf has 57 listings; Every is not a car on the site.
- **Pages:** search page `https://riyasewana.com/search/{category}/{make}/{model}?page=N`, 40 cards per page, header
  `Displaying 1 - 40 of 549 Search Results`. Cards: `li.v-card` → `.v-card-title a[href]` (`/buy/...-{id}`),
  `.v-card-price`, `.v-card-year`, `.v-card-meta` (town · km), `.v-card-date`. Promoted "TOP AD" cards repeat across
  pages. Detail page: `<h1>Toyota Aqua 2015 Car (Used)</h1>` and label/value pairs `Location, Year, Mileage, Make,
  Model, Gear, Fuel Type, Engine (cc), Condition, Ad Date, Options, More Details`. The page also shows "Posted by
  <name>" (PII: never stored in any output).
- **Data quality:** the sample Aqua (a hybrid-only model) was listed as `Fuel Type: Petrol`, so `model_specs.csv` must
  be able to override fuel for single-powertrain models. Location is a **town**, not a district.

## Global Constraints

- All commands run from `used car price/`, using `..\.venv\Scripts\python.exe` (no pip in the venv: `uv pip install`).
- ruff: line length 120, rules E, F, I, B, UP; pytest `pythonpath = ["."]`, `testpaths = ["tests"]` (copy
  `paddy rice yield/pyproject.toml`).
- `RANDOM_STATE = 42` everywhere.
- Scraper: one request at a time, `DELAY_S = 3.0` minimum between requests, User-Agent
  `"CM3720-student-project/0.1 (university coursework)"`, every response cached under `data/raw/riyasewana/`
  (gitignored), never re-fetched. Any non-200, a CAPTCHA, or a login wall → raise `ScrapeBlocked`, stop, tell the user.
- Published / committed data never contains: seller names, phones, emails, addresses, profile links, photos, titles,
  descriptions, raw URLs. `data/raw/` and `data/interim/` are gitignored.
- Target `log(price_lkr)`. Price kept only in `[500_000, 150_000_000]`; mileage ≤ 500,000 km; `yom ≤ scrape year`.
- Duplicate fingerprint: (make, model, yom, mileage rounded to 1,000 km, price rounded to Rs. 50,000, town), joined
  with description TF-IDF cosine > 0.9.
- Grouped split by `dup_group`: 70 / 15 / 15, seeded; tuning = `GroupKFold(5)` inside train only. Test scored once.
- Optuna: 40–60 trials per model (CatBoost 40, LightGBM 60).
- Verdict: asking < 0.8 × q10 → "Suspiciously cheap"; 0.8 × q10 ≤ asking < q10 → "Good deal"; q10 ≤ asking ≤ q90 →
  "Fair"; asking > q90 → "Overpriced".
- What-if factor range: −30 % to +50 % of the excise rate. Caption verbatim: *"Scenario estimate: the model learns how
  prices relate to tax across cars. It is not a proven causal effect."*
- No tax rate is typed from memory. Each `tax_table.csv` row has `gazette_no` + `page`, or `status = needs_check`
  and an empty rate.
- Work on branch `used-car-build`; push the branch after each task. Ask the user before merging to `main`,
  deploying, or publishing the dataset. Commit prefixes: `data:`, `feat:`, `models:`, `app:`, `docs:`, `test:`.

## Review Focus

1. **Asking price typed in lakhs or with a typo** (e.g. 75 instead of 7,500,000): the verdict must refuse values below
   Rs. 500,000 with a message, not call it "Suspiciously cheap". → `test_verdict_rejects_implausible_asking` (Task 9).
2. **A car outside the training range** (yom older than the train minimum, or mileage above the train 99th
   percentile): the app shows a warning that the estimate is extrapolated. → `test_out_of_range_warning` (Task 9).
3. **Excise unknown** (`needs_check` band, or an EV with no kW): `excise_estimate` returns `None`, the model gets NaN,
   and the what-if tab says "tax rate not verified for this car" instead of using 0. → `test_excise_needs_check_is_none`
   (Task 3), `test_what_if_disabled_without_excise` (Task 9).
4. **Leasing-instalment or "Negotiable" price shown as the price**: `parse_price` returns `None` for non-numeric text,
   and the cleaner drops prices below Rs. 500k with the reason logged. → `test_parse_price_cases` (Task 2),
   `test_clean_drop_reasons` (Task 4).
5. **The same car in train and test** (reposts with an edited price): the grouped split must keep each `dup_group` in
   one split. → `test_split_keeps_groups_together` (Task 4).

---

### Task 0: Skeleton, config, decisions

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `packages.txt`, `.gitignore`,
  `app/requirements.txt` (`-r ../requirements.txt`), `.streamlit/config.toml`, `src/__init__.py`, `src/config.py`,
  `src/{data,features,models,explain,app_logic}/__init__.py`, `tests/test_config.py`, `LICENSE` (MIT, code only)
- Modify: `docs/DECISIONS.md` (append D10–D14), `../README.md` (status unchanged; table already lists the folder)

**Interfaces:**
- Produces in `src/config.py`: `PROJECT_ROOT, DATA_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REFERENCE_DIR,
  MODELS_DIR, FIGURES_DIR, REPORTS_DIR: Path`; `RANDOM_STATE = 42`; `SCRAPE_YEAR = 2026`;
  `MODELS: list[tuple[str, str, str]]` = (category, make_slug, model_slug) for the 19 models below;
  `DETAIL_CAP = 200`; `PRICE_MIN = 500_000`; `PRICE_MAX = 150_000_000`; `MILEAGE_MAX = 500_000`;
  `CAT_FEATURES`, `NUM_FEATURES`, `TIER1`, `TIER2`, `TIER3: list[str]`; `TARGET = "log_price"`.
- MODELS: cars → toyota/{vitz, aqua, axio, premio, allion, prius, corolla, yaris}, honda/{fit, grace, civic},
  suzuki/{wagon-r, alto, swift}; suvs → honda/vezel, toyota/{raize, c-hr}, nissan/x-trail. (18; Leaf dropped, see D12.)

- [ ] **Step 1:** Write `tests/test_config.py::test_models_unique_and_cap`: 18 unique entries, every category in
      `{"cars", "suvs"}`, `DETAIL_CAP == 200`, `set(TIER1+TIER2+TIER3) == set(CAT_FEATURES+NUM_FEATURES)`.
- [ ] **Step 2:** Run `..\.venv\Scripts\python.exe -m pytest -q` → FAIL (no module).
- [ ] **Step 3:** Write the config files. `requirements.txt` = paddy's minus xgboost/plotly if unused;
      `requirements-dev.txt` adds `beautifulsoup4`, `pdfplumber`, `optuna`, `nbclient`, `nbformat`, `ipykernel`,
      `pytest`, `ruff`. `.gitignore` = paddy's plus `data/raw/`, `data/interim/`. Install with
      `uv pip install --python ..\.venv beautifulsoup4`.
- [ ] **Step 4:** Append DECISIONS rows:
      D10 robots / terms checked 5 Dec 2026 (quote both), user chose scrape + facts-only publication;
      D11 riyasewana only (ikman stretch); SUVs scraped from the `suvs` category;
      D12 final 18 models: Every not a car, Leaf (57 < 80 listings) dropped → no EVs in core, EV tax rows future work;
      D13 newest `DETAIL_CAP = 200` detail pages per model (≈ 3.5 h at 3 s) because all 12.6k would take ≈ 10 h;
      D14 location feature = town (collapsed to "other" below 20 train rows); district mapping is stretch.
- [ ] **Step 5:** `ruff check .` and `pytest -q` → PASS. `git checkout -b used-car-build`, commit
      `build: project skeleton, config and scraping decisions`, push the branch.

### Task 1: Polite cached scraper (start the crawl at the end of this task)

**Files:**
- Create: `src/data/scrape_riyasewana.py`, `tests/fixtures/search_page.html`, `tests/fixtures/detail_page.html`,
  `tests/test_scrape.py`

Fixtures are **hand-written minimal HTML** using the real class names and labels above, with made-up values and no
real seller name (use "Posted by Test Seller").

**Interfaces:**
- `class ScrapeBlocked(RuntimeError)`
- `fetch_cached(url: str, cache_dir: Path, session: requests.Session, delay_s: float = DELAY_S) -> str` — cache file
  name = sha256(url)[:16] + ".html"; sleeps only before real requests; raises `ScrapeBlocked` on status ≠ 200 or if
  the body contains "captcha" (case-insensitive).
- `search_url(category: str, make: str, model: str, page: int) -> str`
- `parse_search_page(html: str) -> tuple[int | None, list[str]]` — (total results, detail URLs in page order).
- `crawl(models=MODELS, cap=DETAIL_CAP) -> Path` — pages 1.. until `cap` unique detail URLs per model; then the
  detail pages; writes `data/raw/riyasewana/manifest.json` (`{model_key: {"total": int, "urls": [...],
  "fetched_at": iso}}`). Resumable: cached pages cost no request.
- CLI: `python -m src.data.scrape_riyasewana [--cap 200] [--models toyota/aqua ...]`

- [ ] **Step 1:** Tests: `test_parse_search_page` (fixture → total `549`, 3 URLs, a repeated TOP AD URL appears once);
      `test_search_url` (`("suvs","honda","vezel",2)` → `https://riyasewana.com/search/suvs/honda/vezel?page=2`);
      `test_fetch_cached_uses_cache` (pre-written cache file, session mock never called);
      `test_fetch_blocked_on_captcha` (mock 200 with "CAPTCHA" body → `ScrapeBlocked`);
      `test_fetch_blocked_on_403`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `data: add a polite cached riyasewana scraper`.
- [ ] **Step 6:** Smoke run `--models toyota/aqua --cap 5` → 5 detail pages cached, manifest written.
- [ ] **Step 7:** Start the full crawl **in the background** (`run_in_background`), ≈ 3.5 h. Tasks 2–3 proceed
      meanwhile on cached pages. If it raises `ScrapeBlocked`, stop and tell the user.

### Task 2: Parsers and PII scrub → `data/interim/parsed_listings.csv`

**Files:**
- Create: `src/data/parse_listings.py`, `tests/test_parse.py`

**Interfaces:**
- `parse_price(text: str) -> int | None` — "Rs. 7,500,000" → 7500000; "72.5 lakhs" → 7250000; "7.25M" → 7250000;
  "Negotiable" / "" → None.
- `parse_mileage(text: str) -> int | None` — "100,000 km" → 100000; "" → None.
- `parse_cc(text: str) -> int | None` — "1500" / "1500cc" → 1500; "0" / "" → None.
- `scrub_text(text: str) -> str` — removes SL phone numbers (`07X XXX XXXX`, `+94 7X…`, `0XX-XXXXXXX`), emails, URLs.
- `listing_id(source: str, source_id: str) -> str` — sha256 hex of `f"{source}:{source_id}"`.
- `parse_detail_page(html: str, url: str) -> dict` — keys: `listing_id, source, scraped_at, posted_at, make, model,
  title_condition, yom, mileage_km, engine_cc, fuel_type, transmission, condition, town, options, price_lkr,
  is_negotiable, description_clean`. Never returns the seller name or URL.
- `main()` — parses every cached detail page in the manifest → `data/interim/parsed_listings.csv`.

- [ ] **Step 1:** Tests: `test_parse_price_cases` (all cases above), `test_parse_mileage`, `test_parse_cc`,
      `test_scrub_text` (`"call 077 123 4567 or a@b.lk"` → no digits run ≥ 9, no "@"),
      `test_parse_detail_page_fixture` (fields equal fixture values; `"Test Seller"` not in any value).
- [ ] **Step 2–4:** FAIL → implement (BeautifulSoup; label/value pairs by label text) → PASS.
- [ ] **Step 5:** Commit `data: parse listing pages and scrub personal data`.

### Task 3: Reference tables and excise feature

**Files:**
- Create: `data/reference/model_specs.csv`, `data/reference/tax_table.csv`, `data/reference/SOURCES.md`,
  `src/features/tax.py`, `tests/test_tax.py`

**Interfaces:**
- `model_specs.csv` columns: `make, model, body_type, fuel_override, motor_kw, source_url`. `fuel_override` is
  set only for single-powertrain models (e.g. aqua, prius → hybrid), with a source URL; otherwise empty.
- `tax_table.csv` columns (PLAN §6): `fuel_type, age_band, capacity_unit, band_min, band_max, rate_lkr_per_unit,
  gazette_no, page, status`.
- `load_tax_table(path=REFERENCE_DIR / "tax_table.csv") -> pd.DataFrame`
- `excise_estimate(fuel_type: str, age_years: int, engine_cc: float | None, motor_kw: float | None,
  table: pd.DataFrame, rate_factor: float = 1.0) -> float | None` — finds the one band row; `None` if no row, the row
  is `needs_check`, or the capacity is missing; if the gazette gives a second rule ("whichever is higher"),
  return the max.

- [ ] **Step 1:** Tests on a **synthetic 3-row table built in the test** (made-up rates, clearly labelled):
      `test_excise_band_lookup` (cc in the middle band → rate × cc), `test_excise_band_edges` (band_min and band_max
      inclusive / exclusive as the gazette states — pin it after reading), `test_excise_needs_check_is_none`,
      `test_excise_rate_factor_scales` (factor 1.5 → 1.5×).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Download Gazettes 2418/43 and 2421/42 from documents.gov.lk into `data/reference/gazettes/`
      (gitignored if > 5 MB). Read the HS 87.03 petrol and hybrid rows with pdfplumber; type each row with its page.
      Any row not read with confidence → `needs_check`, rate empty. **Show the user the table and ask them to confirm
      it against the PDF.**
- [ ] **Step 6:** Commit `data: add the gazette excise table, model specs and the excise feature`.

### Task 4: Clean, dedupe, features, split → `data/processed/used_cars_lk.csv` + data card

**Files:**
- Create: `src/data/clean.py`, `src/data/dedupe.py`, `src/features/text_flags.py`, `src/features/build_features.py`,
  `src/data/build_dataset.py`, `config/text_flags.yaml` (keyword lists), `DATA_CARD.md`,
  `tests/test_clean.py`, `tests/test_dedupe.py`, `tests/test_text_flags.py`, `tests/test_dataset.py`

**Interfaces:**
- `clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]` — applies fuel_override, drops
  condition "Brand New", applies the bounds in Global Constraints; returns drop-reason counts.
- `assign_dup_groups(df: pd.DataFrame) -> pd.Series` (int `dup_group`) — fingerprint ∪ TF-IDF > 0.9, union-find.
- `text_flags(text: str) -> dict[str, int]` — `one_owner, owners_n, agent_maintained, accident_free_claim, leased,
  modified, good_condition_claim` (PLAN §6 patterns).
- `add_features(df, tax_table, specs) -> pd.DataFrame` — `age, km_per_year, body_type, motor_kw,
  excise_estimate_lkr, log_price` + flags.
- `grouped_split(df, groups: str = "dup_group", sizes=(0.70, 0.15, 0.15), seed=RANDOM_STATE) -> pd.Series`
  (`split` ∈ train / validation / test).
- `build_dataset.main()` writes `data/processed/used_cars_lk.csv` (**published columns only**: no
  `description_clean`, no title), `data/processed/used_cars_lk_full.parquet` (gitignored), and
  `reports/cleaning_summary.json` (drop reasons, duplicates removed).

- [ ] **Step 1:** Tests: `test_clean_drop_reasons` (row with price 25,000 dropped under "price_below_min"),
      `test_fuel_override` (aqua listed petrol → hybrid), `test_dup_groups_fingerprint` (two rows differing only in
      price by Rs. 20k → same group), `test_text_flags_cases` (one example per flag, incl. "1st owner", "non accident"),
      `test_split_keeps_groups_together`, `test_published_columns_have_no_text` (no `description`/`title`/`url`
      column, no value matching the phone regex).
- [ ] **Step 2–4:** FAIL → implement → PASS (on fixture-sized frames).
- [ ] **Step 5:** When the crawl has finished: run Task 2 `main()`, then `python -m src.data.build_dataset`.
      Record row counts in DECISIONS.
- [ ] **Step 6:** Write `DATA_CARD.md`: source + terms note + takedown contact line, record count, every column,
      limitations (asking prices, seller claims, town not district, newest-200 sample, Mar–Dec 2026 window).
- [ ] **Step 7:** Commit `data: build the cleaned, deduplicated dataset and data card` and push.

### Task 5: EDA figures

**Files:** Create `notebooks/01_eda.ipynb` (executed via nbclient), figures `reports/figures/eda_*.png`.

- [ ] **Step 1:** Plots: price vs age by fuel, price vs mileage, price by model (box), excise vs log price, missingness.
      Train split only.
- [ ] **Step 2:** Execute headless: `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb`
      → exits 0, 5 PNGs exist. **Step 3:** Commit `docs: add EDA notebook and figures`.

### Task 6: Evaluation helpers and baselines

**Files:** Create `src/models/evaluate.py`, `src/models/baselines.py`, `tests/test_evaluate.py`

Copy and adapt `paddy rice yield/src/models/evaluate.py` and `baselines.py`.

**Interfaces:**
- `price_metrics(log_true: np.ndarray, log_pred: np.ndarray) -> dict[str, float]` — keys `mae_lkr, rmse_lkr,
  mape, median_ape, r2_log`, computed after `exp`.
- `load_split(name: str, tiers=("TIER1","TIER2","TIER3")) -> tuple[pd.DataFrame, pd.Series, pd.Series]`
  (X, y, groups)
- `MedianLookupBaseline` (fit/predict, median log price by (model, yom), backing off to model, then the global median),
  `make_linear_baseline()`, `make_tree_baseline()` → sklearn estimators/pipelines (one-hot fitted in-pipeline).
- `baselines.main()` → `models/metrics_baselines.json` (validation only).

- [ ] **Step 1:** Tests: `test_price_metrics_perfect` (mape 0, r2 1), `test_price_metrics_known` (true [ln 1e6],
      pred [ln 1.1e6] → mape 0.10 ± 1e-9), `test_median_lookup_backoff` (unseen yom → model median).
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** run `python -m src.models.baselines`; commit
      `models: add baselines and price metrics`.

### Task 7: Optuna tuning (CatBoost, monotonic LightGBM)

**Files:** Create `src/models/tune.py`, `tests/test_tune.py` (adapt paddy `tune.py`; swap year folds for
`GroupKFold(5)` on `dup_group` inside train).

**Interfaces:**
- `make_model(name: Literal["catboost","lightgbm"], params: dict, feature_names: list[str])` — LightGBM gets
  `monotone_constraints` = +1 for `excise_estimate_lkr`, `yom`; −1 for `mileage_km`, `age`; 0 otherwise.
- `cv_rmse(name, params, X, y, groups) -> float`
- `main()` → `models/tuning_results.json` (search spaces, best params, CV RMSE, trials) +
  `reports/figures/tuning_{history,importance}_{model}.png`. CLI `--trials`.

- [ ] **Step 1:** Tests: `test_monotone_vector_matches_features` (length and signs by name),
      `test_lightgbm_monotone_in_excise` (fit on 300 synthetic rows; predictions non-decreasing as excise rises).
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** run tuning (background if slow); commit
      `models: tune CatBoost and monotonic LightGBM with grouped CV`.

### Task 8: Ensemble, model choice, single test score, ablation, leakage check

**Files:** Create `src/models/train.py`, `src/models/ablation.py`, `reports/results.md`; reuse paddy
`ensembles.py` ideas (stacking with non-negative RidgeCV on out-of-fold predictions; voting).

**Interfaces:**
- `train.main()` → picks the lowest **validation** log-RMSE among catboost / lightgbm / voting / stacking, refits on
  train+validation, scores test **once**, writes `models/final_model.joblib`, `models/metrics.json`
  (`{"validation": {...}, "test": {...}, "chosen": str}`), `models/feature_list.json`,
  `models/predictions_test.csv`.
- `ablation.main()` → `models/ablation.json` and a table in `reports/results.md`: tier1 / tier1+2 / tier1+2+3,
  same tuned LightGBM, grouped CV on train; plus the leakage check (test score when duplicates are not removed).

- [ ] **Step 1:** Test `test_stacking_weights_nonnegative` (synthetic). FAIL → implement → PASS.
- [ ] **Step 2:** Run `train`, then `ablation`. Write results.md **only from the JSON files**. Report honestly even if
      tier 3 does not help.
- [ ] **Step 3:** Commit `models: choose the final model on validation and score the test set once`.

### Task 9: Intervals, SHAP, app logic and Streamlit app

**Files:**
- Create: `src/models/intervals.py`, `src/explain/shap_analysis.py`, `src/app_logic/verdict.py`,
  `src/app_logic/what_if.py`, `app/utils.py`, `app/streamlit_app.py`, `tests/test_verdict.py`,
  `tests/test_what_if.py`, `tests/test_intervals.py`, `tests/test_app.py`

**Interfaces:**
- `intervals.main()` → LightGBM quantile models α = 0.10 / 0.50 / 0.90 (tuned params), CQR offset from validation;
  saves `models/quantile_models.joblib` (`{"q10","q50","q90","cqr_offset"}`) and coverage + mean width on test to
  `models/metrics.json["intervals"]`.
- `predict_range(models: dict, X: pd.DataFrame) -> pd.DataFrame` (`q10, q50, q90` in LKR, sorted so q10 ≤ q50 ≤ q90).
- `@dataclass Verdict(label: str, detail: str)`; `verdict(asking: float, q10: float, q50: float, q90: float,
  cheap_factor: float = 0.8) -> Verdict` — `ValueError` if asking < `PRICE_MIN` or q10 > q90.
- `what_if_curve(models: dict, row: pd.DataFrame, table: pd.DataFrame, factors=np.linspace(0.7, 1.5, 9))
  -> pd.DataFrame | None` (`factor, excise_estimate_lkr, q10, q50, q90`); `None` when the base excise is `None`.
- `app/utils.py`: `load_artifacts() -> dict`, `build_row(inputs: dict, specs, tax_table) -> pd.DataFrame`,
  `out_of_range(row, train_stats: dict) -> list[str]`, `explain_in_words(shap_row, top=5) -> list[str]`
  ("2018 model: +Rs. 400k").
- `shap_analysis.main()` → `shap_bar.png`, `shap_beeswarm.png`, 3 waterfalls (typical, biggest under-, biggest
  over-estimate), `shap_dependence_excise.png`, `reports/shap_notes.md`.

- [ ] **Step 1:** Tests: `test_verdict_bands` (q10=4e6, q50=5e6, q90=6e6: 3.0e6 → "Suspiciously cheap",
      3.2e6 → "Good deal", 4e6 → "Fair", 6e6 → "Fair", 6.1e6 → "Overpriced"),
      `test_verdict_rejects_implausible_asking` (75 → ValueError), `test_verdict_rejects_crossed_quantiles`,
      `test_what_if_disabled_without_excise` (→ None), `test_what_if_q50_monotone` (tiny monotonic LightGBM fixture:
      q50 non-decreasing over factors), `test_out_of_range_warning` (yom 1990 → one warning),
      `test_predict_range_sorted`, `test_app_runs` (`streamlit.testing.v1.AppTest.from_file(...).run()` → no exception).
- [ ] **Step 2–4:** FAIL → implement → PASS. App layout: sidebar inputs (make → model → condition, yom slider,
      mileage, asking price, optional description box → `text_flags`); tabs **Worth buying?**, **Why this price**,
      **Tax what-if** (with the verbatim caption), **About** (sources, terms note, limitations, links).
- [ ] **Step 5:** Run `intervals`, then `shap_analysis`; `streamlit run app/streamlit_app.py` locally and click
      through all tabs. Commit in three steps: `models: add calibrated quantile ranges`, `docs: add SHAP analysis`,
      `app: add the worth-buying Streamlit app`. Push.

### Task 10: Packaging, deployment hand-off, write-up

**Files:** Create `src/data/package_dataset.py`, `kaggle/dataset-metadata.json`, `docs/DEPLOYMENT.md`,
`reports/report_outline.md`, `reports/slides_outline.md`, `scripts/make_zip.py`; modify `README.md`, `../README.md`.

- [ ] **Step 1:** `package_dataset.main()` → `dist/kaggle/` and `dist/huggingface/` with the facts-only CSV,
      `tax_table.csv` and `DATA_CARD.md`. Test `test_package_contains_no_text_columns`.
- [ ] **Step 2:** `docs/DEPLOYMENT.md` adapted from paddy (main file `used car price/app/streamlit_app.py`,
      Python 3.12). **Ask the user** to merge to `main`, deploy on Streamlit Community Cloud and publish the dataset;
      they run those with their own accounts.
- [ ] **Step 3:** After the user sends the links: fill the README links table and the app's About tab; README
      sections: idea, results table (from `models/metrics.json`), setup and run, limitations (PLAN §13).
- [ ] **Step 4:** Report and slides outlines covering the brief's §3 item 4 headings and the 5-minute talk;
      `scripts/make_zip.py` builds `dist/used-car-worth-source.zip` from `git ls-files`.
- [ ] **Step 5:** Final check: `ruff check .`, `pytest -q` all pass; the CLAUDE.md "Definition of done" list ticked.
      Commit `docs: complete README, deployment guide, report and slides outlines`.

## Stretch (only after the deployed app works)

ikman second source + cross-site dedupe; town → district map; CBSL / customs features; Leaf / EV rows; market monitor;
weekly rescrape (PLAN §12, phase 13).
