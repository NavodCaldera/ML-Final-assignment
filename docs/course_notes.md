# Course Notes — what the slides and labs teach, and how this project follows them

Sources:
- the previous batch's lecture slides (Units 01–11: Introduction, Multiple Linear Regression, Feature Engineering,
  Logistic Regression, Generalization & Evaluation Metrics, Decision Trees, Random Forests, Bayesian Learning, SVM,
  Clustering, SHAP Analysis)
- the lab notebooks (Linear Regression, Data Preprocessing & Logistic Regression, Decision Trees, Random Forest, Ensemble
  real-world problem, SVM)

## Lecture slides

### Feature engineering (Unit 03, Unit 02)
- **Missing values**: types MCAR / MAR / MNAR. Dropping rows biases results unless data is MCAR. Mean/median/mode
  imputation reduces variance. Regression or KNN imputation is also covered.
- **Outliers**: found with percentiles or box plots. Treated by removing, capping at quantiles, or IQR limits.
- **Transforms**: check skew with a histogram or Q-Q plot. Log transform for right-skewed positive data. Box-Cox and
  Yeo-Johnson are also covered.
- **Encoding**: one-hot suits linear models. Label encoding works for trees but imposes an order and cannot handle
  unseen categories.
- **Scaling**: standardisation, or min-max (sensitive to outliers).
- **Definition**: feature engineering means designing new features by transforming or combining existing ones.

### Evaluation and generalisation (Unit 05, Units 04 and 07)
- **(R)MSE** is sensitive to single large errors. **MAE** is more robust.
- **Relative squared error** = MSE(model) / MSE(predict the mean), which equals 1 − R².
- **Validation set** picks the algorithm and its settings. **Test set** is run once. 5- and 10-fold cross-validation.
  Paired t-test on per-fold errors.
- **Bias–variance**: training error vs generalisation error, under- and over-fitting. Remedies: more data, feature
  selection, regularisation.
- **Not taught**: R², adjusted R², MAPE, MASE. The report defines them.

### Ensembles (Units 06–07)
- Bagging lowers variance but not bias. The variance formula ρσ² + (1 − ρ)σ²/B motivates decorrelating the trees.
- Random forest: a random subset of m of the p features at each split, out-of-bag (OOB) error, variable importance.
- Boosting is mentioned only by name (Unit 01). The report must explain gradient boosting (LightGBM, CatBoost) as
  sequentially reducing bias.

### SHAP (Unit 11)
- Shapley values from cooperative game theory: features are the players, the prediction is the payout.
- Axioms: dummy, efficiency (Σφ = f(x) − E[f(X)]), symmetry, linearity.
- Explanations are contrastive against a reference distribution, and their uncertainty should be shown.
- The slides do not show the beeswarm, waterfall or dependence plots, or TreeSHAP. The report introduces them and ties
  them to the efficiency axiom.

## Labs

- **Libraries**: pandas, numpy, matplotlib, seaborn; sklearn `Pipeline` + `ColumnTransformer` (impute → log1p → scale;
  one-hot with `handle_unknown="ignore"`); `GridSearchCV`; `cross_validate` with mean/std tables.
- **Conventions**: `RANDOM_STATE = 42`; 80/20 splits; imputers and scalers fitted on the training split only; matplotlib
  rcParams with no top/right spines and a light grid; left-aligned titles that state the finding; a "From these plots we
  conclude…" note after the figures.
- **Ensembles shown**: soft voting (RF + Gradient Boosting), stacking, bagging written by hand. Models are compared by
  accuracy.
- **Not covered**: regression metrics, LightGBM/CatBoost/XGBoost, Optuna, saving models, time-series validation. These
  are this project's own additions.
- **Avoid**: one lab fits the scaler and SMOTE before the train/test split, which leaks test data.

## How this project follows the course

| Course idea | Where it shows up |
|---|---|
| Log transform for skewed positive data | Log-return target, log-price lags |
| Validation for settings, test run once | Chronological train / validation / test; 2026 test year used once |
| MAE vs RMSE, predict-the-mean baseline | Both metrics reported; naive and Linear/Ridge baselines; MASE vs naive |
| Bagging vs boosting, bias–variance | Justifies gradient-boosted trees (LightGBM/CatBoost) over a single model |
| Paired t-test | Paired test on daily errors, model vs baseline |
| SHAP efficiency and uncertainty | Waterfall plot shows Σφ = forecast − base value; prediction intervals shown in the app |
| Lab plot style, `RANDOM_STATE = 42` | All figures and scripts |
