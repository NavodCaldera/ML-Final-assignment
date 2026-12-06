# CLAUDE.md: Used Car Worth (CM3720 final assignment)

Instructions for any coding agent working in this folder. Read this file first, then `docs/PLAN.md` (what to build,
phase by phase), `docs/DECISIONS.md` (choices already made) and `docs/RELATED_WORK.md` (why the project differs from
earlier work).

## What this project is

**"Is This Used Car Worth Buying?"** A tax-aware fair-value and deal checker for Sri Lanka's used car market after
vehicle imports reopened in February 2025.

The user enters a car's details and its asking price. The app returns:

1. a **fair price range** (10th / 50th / 90th percentile),
2. a **verdict**: Good deal / Fair / Overpriced / Suspiciously cheap,
3. a **SHAP explanation** of the price,
4. a **tax what-if**: how the car's value would move if the gazette excise rates changed.

The individual assignment brief (CM3720, University of Moratuwa) requires: a local Sri Lankan dataset that is
published with a data card, a complex model (CatBoost, LightGBM, stacking or voting) compared against simple baselines,
documented hyperparameter tuning, a user-facing application, a **working public deployment** (a hard pass
requirement), and a public GitHub repo with regular, clearly described commits.

## Folder and repo rules

- This project lives **only** in `used car price/`. Never modify `paddy rice yield/`; it is a separate, finished
  project. You may read it to copy patterns (it already solved tuning, SHAP, Streamlit and deployment for this course).
- Every command runs **from inside this folder**: `cd "used car price"`.
- Match the paddy project's conventions:
  - Python **3.12**; code under `src/` run as modules (`python -m src.data.scrape_riyasewana`).
  - `requirements.txt` holds only what the deployed app needs; `requirements-dev.txt` adds scraping, tuning, notebooks
    and tests.
  - `ruff` (line length 120, rules E, F, I, B, UP) and `pytest` with `pythonpath = ["."]`, configured in
    `pyproject.toml`.
  - Every decision goes into `docs/DECISIONS.md` as a new row: number, date, decision, why.
  - Figures go into `reports/figures/`; metrics and tuning results go into `models/*.json`.
- Commit **small and often**, one logical step per commit, with a clear message in the repo's style
  (`data: ...`, `feat: ...`, `models: ...`, `app: ...`, `docs: ...`, `test: ...`). The brief penalises a history of
  one or two big commits.

## Hard rules

1. **Never invent numbers.** Tax rates come from the gazette PDFs listed in `docs/PLAN.md`. If a rate cannot be read
   with confidence, leave it blank, mark it `needs_check` in the tax table and tell the user. Results in the README
   and report come only from files in `models/` and `reports/`.
2. **Scrape politely and legally.**
   - Read each site's `robots.txt` and terms first.
   - Use one request at a time with at least a 2–3 second delay and an honest User-Agent.
   - Cache the raw HTML under `data/raw/` so nothing is fetched twice.
   - If a site blocks the scraper, its robots.txt or terms forbid it, or it shows a CAPTCHA, **stop and report to the
     user**. Never bypass blocks, rotate IPs or solve CAPTCHAs.
   - After a rate-limit block (HTTP 429), the scraper may be restarted **only when the user approves it**, after a
     cool-down of at least an hour, at a slower pace (at least 6 s between requests (briefly 5 s, D46, then back to 6 s); lowered from 15 s by the user on 5-6 Dec 2026, D36-D38, D42-D46), with the same honest
     User-Agent and IP. If it is blocked again, stop and report again. A CAPTCHA, or robots.txt / terms forbidding
     the crawl, still means stop for good.
3. **No personal data** in anything committed or published: no seller names, phone numbers, emails, exact
   addresses, profile links or photos. Keep only vehicle fields, district, price, listing date, description text
   (with phone numbers and emails scrubbed by regex) and a hashed listing ID.
4. **No leakage.**
   - Remove duplicate listings before splitting.
   - Split by group, so copies of one car never sit in both train and test.
   - Fit any learned preprocessing on training data only.
   - Choose models on validation; score the test set **once**, after the choice, and change nothing afterwards.
5. **Ask the user before:** publishing the dataset (Kaggle or Hugging Face), deploying, pushing to `main`, adding a
   paid service, or changing the project scope.
6. **Be honest in the write-up.** If a feature (for example the tax feature or colour) does not help, report that
   result. Do not tune on the test set to make it look better.

## Time budget

The course deadline is very close (the paddy plan lists 6 December 2026). Build the **core** path end to end first
(scrape → clean → baselines → tuned CatBoost / LightGBM → app → deploy). Add **stretch** items only after the app is
deployed and working. `docs/PLAN.md` marks every item as core or stretch.

## Definition of done

- [ ] `data/processed/used_cars_lk.csv` plus `DATA_CARD.md`; `data/reference/tax_table.csv` with its sources
- [ ] Baselines (linear regression on log price, decision tree) and tuned CatBoost + LightGBM, plus stacking or
      voting; metrics saved in `models/metrics.json`
- [ ] Quantile models (or conformal intervals) with a coverage check
- [ ] SHAP global and local figures
- [ ] Streamlit app with the four parts listed above, plus tests for its helper logic
- [ ] Public deployment link working; README with the dataset link, setup / run steps and the deployment link
- [ ] `ruff check .` and `pytest` pass
