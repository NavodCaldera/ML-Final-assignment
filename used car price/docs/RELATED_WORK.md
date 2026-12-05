# Related Work

Earlier work on used car price prediction, and how this project differs. Each entry was described from its abstract
or repository record. **Before citing in the report, open each paper and confirm its models, data and results**, then
cite it in IEEE style.

## Sri Lankan work

| # | Work | What it did | Gaps this project fills |
|---|---|---|---|
| 1 | T. P. Jayadeera and D. J. Jayamanne, "Fair Price Prediction System for Used Cars in Sri Lanka Using Machine Learning and Robotic Process Automation," ICOBI 2019, NSBM Green University, pp. 248–253 | Random Forest and multiple linear regression on Sri Lankan car advertisements collected with RPA. Motivated by rising import taxes and unrealistic seller prices. | Data from before the ban and the 2025 reopening; basic models; a single price; tax only mentioned as motivation, not used as a feature |
| 2 | K. P. N. T. De Silva et al., "AI-Driven Vehicle Valuation and Market Trend Analysis for Sri Lanka's Automotive Sector," IEEE I2CACIS 2025 (SLIIT), DOI 10.1109/I2CACIS65476.2025.11101629 | Deep learning (CNN, LSTM) for vehicle identification, damage detection, market trends and sustainability assessment | Image and deep-learning focus; no tax-policy features; no verdict on a listing's asking price |
| 3 | EstiMotor (GitHub: AshanSalinda/EstiMotor, 2024) | Sri Lankan used vehicle price estimator with web scraping, microservices and a Chrome extension | Engineering focus; a single price; no uncertainty, no policy awareness, no published evaluation |

## International work

| # | Work | What it did | Lesson / gap |
|---|---|---|---|
| 4 | S. Pudaruth, "Predicting the price of used cars using machine learning techniques," 2014 (Mauritius) | About 200 cars, several algorithms | Small data gives poor accuracy → limit the scope to well-listed models |
| 5 | N. Pal et al., "How much is my car worth? A methodology for predicting used cars prices using Random Forest," arXiv:1711.06970, 2017 | Random Forest on a Kaggle dataset, served as a web page | Foreign data; one model; a single price |
| 6 | C. Longani, S. P. Potharaju and S. Deore, "Price Prediction for Pre-Owned Cars Using Ensemble Machine Learning Techniques," 2021, IOS Press (DOI 10.3233/APC210194) | Random Forest and XGBoost for the Mumbai market | Ensembles, but no tax features, no range, no explanation |
| 7 | S. N. K. Reddy and S. M. Kumar, "A Comparative Analysis of XGBoost Model and AdaBoost Regressor for Prediction of Used Car Price," SCITEPRESS, 2023 | XGBoost vs AdaBoost | An accuracy comparison only; no deployment or decision support |

## How this project differs

| Aspect | Earlier work | This project |
|---|---|---|
| Question | "What is the price?" | "Is this car worth buying at this asking price?" (range + verdict) |
| Market period | Before the ban, or a generic market | After the February 2025 reopening |
| Tax / policy | Background at most | `excise_estimate_lkr` feature from the 2025 gazettes, plus a tax what-if |
| Output | One number | A calibrated 80% range (quantile regression, CQR) |
| Explanations | Global importance at most | SHAP for every prediction |
| Models | RF, linear regression, XGBoost, CNN / LSTM | CatBoost + LightGBM with monotonic constraints, stacked; Optuna tuning |
| Evaluation | Random split, often with duplicate listings | Duplicates removed, grouped split, ablation by feature tier, interval coverage |
| Listing text | Ignored | Keyword flags (owners, agent maintained, accident-free claim, leased) |
| Open data | Usually not published | Dataset + tax table published with a data card |

## Contribution statement (draft for the report)

This project extends earlier Sri Lankan and international work on used car price prediction in five ways:

1. It reframes the task as purchase decision support, judging whether a listing is worth buying.
2. It includes import excise policy as a model feature and as a scenario tool.
3. It gives calibrated price ranges instead of single estimates.
4. It explains every prediction with SHAP.
5. It evaluates the model with leakage-aware grouped validation on data collected after the 2025 market reopening.
