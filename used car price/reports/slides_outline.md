# Slides outline: 5-minute talk (export the deck to PDF)

The brief asks for: the problem and its relevance to Sri Lanka, the dataset, the model and its results, the deployed
application, and a live demo. Eight slides, about 35 seconds each, plus a 90-second demo. Numbers come from the file
in brackets.

1. **Title** (10 s): Is This Used Car Worth Buying?; name, CM3720; app QR code + link.
2. **Problem** (35 s): import ban 2020–2025, reopening under new excise; buyers cannot tell a fair price. Output:
   range + verdict + why + tax what-if.
3. **Data** (40 s): riyasewana.com, polite cached crawl, facts only, published with a data card. Rows, models, dates
   [`DATA_CARD.md`]; drop and duplicate counts [`reports/cleaning_summary.json`]; excise from the 2025 gazettes
   (verified share [`excise_available_share`]).
4. **Method** (35 s): pipeline diagram (README "How it works"); log-price target; grouped split by duplicate group;
   three feature tiers.
5. **Models and tuning** (35 s): baselines vs CatBoost / monotonic LightGBM / ensemble; Optuna with grouped CV
   [`models/tuning_results.json`, `reports/figures/tuning_history_*.png`].
6. **Results** (40 s): one table, validation for all, test once for the chosen model [`models/metrics.json`,
   `models/metrics_baselines.json`]; interval coverage [`metrics.json` → `intervals`]; ablation, honest about the
   tax feature [`models/ablation.json`].
7. **Why this price** (25 s): SHAP bar + one waterfall [`reports/figures/shap_bar.png`, `shap_waterfall_*.png`].
8. **Live demo** (90 s): open the deployed app (wake it up beforehand); enter a car, show verdict, explanation,
   move the excise slider.
9. **Limitations and next steps** (20 s): asking not sale prices; unverified claims; association not causation;
   one snapshot. Links: repo, dataset, app.

Backup: screenshots of each app tab in case the network fails during the demo.
