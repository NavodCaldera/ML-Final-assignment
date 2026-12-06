# Project status and handoff (6 Dec 2026)

Read this first if you are picking up the project. Rules for any agent: [CLAUDE.md](../CLAUDE.md). Every choice
made so far, with its reason: [DECISIONS.md](DECISIONS.md) (D1-D57).

## Links (the three the brief asks for)

| What | Link |
|---|---|
| GitHub repo | https://github.com/NavodCaldera/ML-Final-assignment |
| Dataset (published on GitHub) | https://github.com/NavodCaldera/ML-Final-assignment/tree/main/used%20car%20price/data/processed |
| Live app (Streamlit Community Cloud) | https://ml-final-assignment-wxmeow9sb9xxrsszwhcnme.streamlit.app |

## Assignment brief (CM3720) checklist

| Requirement | Status | Where |
|---|---|---|
| 2.1 Sri Lankan dataset | done: 5,539 used car listings, 13 car models, riyasewana.com + ikman.lk | `data/processed/used_cars_lk.csv` |
| 2.2 Dataset published + data card | done | `data/processed/`, `DATA_CARD.md` |
| 2.3 Complex model vs baselines, tuning, metrics | done: stacking of tuned CatBoost + LightGBM; baselines median lookup, linear regression, decision tree; Optuna tuning; 12-family CV comparison | `models/*.json`, `notebooks/02_explore_and_preprocess.ipynb` |
| 2.4 Application | done: Streamlit, price range + verdict + SHAP + tax what-if | `app/streamlit_app.py` |
| 2.5 Public deployment | done (check it opens in a private window without login) | link above |
| 2.6 Public repo, requirements, README, regular commits | done | this repo |
| Deliverable 4: report | done | `reports/report.pdf` (built from `scripts/make_docs.py`) |
| Deliverable 5: source ZIP | done | `dist/used-car-worth-source.zip` (git-ignored; built by `scripts/make_zip.py`) |
| Deliverable 6: slides PDF | done | `reports/slides.pdf` |
| Submit on Moodle | **not done** (deadline was 4 Dec 2026, so late) | the student uploads report, slides, ZIP |
| 5-minute presentation with live demo | **not done** | slides above |

## Current results (from `models/metrics.json`, 13 car models)

* Chosen model: stacking (lowest validation log-RMSE). Validation MAPE 7.1 %.
* Test, scored once: MAPE 9.7 %, median error 4.5 %, R² (log) 0.929; 80 % range covers 79.7 % of test cars.
* Test MAPE by car model: Premio 4.2, Aqua 4.5, Swift 4.8, Axio 4.9, Wagon R 4.9, Allion 5.1, Vitz 5.1, Fit 5.7,
  Prius 5.7, Alto 6.2, Corolla 20.6, Lancer 33.7. Corolla / Lancer are pulled up by a few impossible prices in the
  test split (e.g. a 2020 Corolla at Rs. 1.7 M); without the 10 worst test cars overall MAPE is 6.6 %.
* 12-model grouped CV (train split): voting 7.20 %, random forest 7.30 %, LightGBM 7.34 %, CatBoost 7.37 %, ...,
  linear regression 8.54 %, kNN 12.36 %.

## Open work

1. **Scraping in progress** (another session): about 200 more listings each for Alto, Vitz and Wagon R (D56-D57).
   When it finishes, the whole pipeline must be re-run **on the student's machine** (raw HTML is only there):
   `bash scripts/rerun_all.sh` from `used car price/` (about 1.5 h; re-runs the notebooks and rebuilds the report,
   slides and ZIP). Then commit and push. An agent without the local files cannot do this step.
2. Proof-read `reports/report.pdf` and `reports/slides.pdf` (name, index number, links, page fit).
3. Check the app opens without login (Manage app → Settings → Sharing → public).
4. Submit on Moodle; prepare the 5-minute talk.

Work that does **not** need the local machine (a browser agent can help): reviewing and improving the report /
slides text in `scripts/make_docs.py`, a presentation script for the 5-minute talk, README wording, and answering
viva-style questions using `docs/DECISIONS.md` and `models/*.json`. Never edit numbers by hand: they come from the
JSON files (CLAUDE.md rule 1).
