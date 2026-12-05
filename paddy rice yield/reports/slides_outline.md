# Slides outline: 5-minute presentation

Seven slides, at most 5 minutes including the live demo. Export the deck as PDF for the submission. Keep the slides
to large figures and a few words; the details are in the report.

| # | Slide | Time | On the slide | What to say |
|---|---|---|---|---|
| 1 | **PaddyCast LK**: problem and why it matters for Sri Lanka | 0:00–0:35 | Title, one-line problem, `eda_yield_trend.png` (top panel) | Rice is the staple; two seasons; DCS yields come months after harvest. The 2021–22 fertilizer crisis cut the Maha yield by 37%, so early, explainable estimates matter. Target = yield per hectare, not production. |
| 2 | **Dataset** | 0:35–1:15 | Sources (DCS 8 workbooks + NASA POWER), 2,375 rows × 38 columns, 25 districts, 1979–2026; Kaggle / HF logos with links; `eda_missing_yield.png` small | Built from official tables, cleaned (0 kg/ha = not reported, "-" rules, scheme areas), merged with weather by season window. Published with a data card. One honest caveat: NASA POWER rainfall drifts over the decades. |
| 3 | **Method** | 1:15–2:00 | Pipeline diagram (README Mermaid); time split bar: train 1984–2013 / validation 2014–2019 / test 2020–2026 | Baselines vs 4 Optuna-tuned tree models, voting and time-aware stacking (RidgeCV on out-of-fold predictions from year folds, so no future leakage). Chosen on validation, tested once. |
| 4 | **Results vs baselines** | 2:00–2:45 | `model_comparison_test.png`, a 3-row table (naive, best baseline, chosen model): RMSE / MAE / R² | Chosen on validation: an equal-weight voting ensemble, 6% lower RMSE than linear regression and 17% lower than naive. Be honest about the test years (2020–26): it beats naive (−7% RMSE) but only ties linear regression (736 vs 734). The 2022 fertilizer crisis, which nothing in training resembles, causes most of the error; without it, RMSE is 450 and R² 0.76. Lesson: last year's yield carries most of the signal, and shocks need new data. |
| 5 | **What drives the predictions (SHAP)** | 2:45–3:25 | `shap_bar.png` + one waterfall | Half of what the model uses is past yields (51%), then the trend (20%); weather is only 14%. Show one waterfall: Mannar Yala 2024 was predicted at about 4,900 kg/ha from strong history, but the real yield was about 2,200. Shocks the inputs cannot see are the main limit. |
| 6 | **Live demo** | 3:25–4:30 | App URL + QR code | Pick a district and the next season, read the prediction and the SHAP chart, then move the what-if rainfall slider to −30% and +30%. Mention the history chart and the Model info tab. |
| 7 | **Limitations and next steps** | 4:30–5:00 | 3–4 bullets + the three links | Coarse point weather and the rainfall drift, shocks that cannot be learned, small data. Next: CHIRPS rainfall, prediction intervals, retraining when DCS publishes. |

## Demo checklist (before the talk)

- Open the app 10 minutes early. A free Streamlit Cloud app that nobody has visited for a while goes to sleep,
  and waking it needs one click and about a minute.
- Keep a screenshot of the Predict tab in the deck as a backup in case the network fails.
- Rehearse with a timer. If you are over time, shorten slides 2 and 3, never the demo.
