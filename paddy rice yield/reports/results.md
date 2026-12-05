# Model comparison

Chosen model (lowest validation RMSE among the tuned models and ensembles): **voting_equal**. Best baseline on validation: **linear_regression**; the chosen model's validation RMSE is 6.4% lower.

## Validation (fit on 1984-2013, predict 2014-2019)

| model | rmse | mae | mape_pct | r2 | n |
|---|---|---|---|---|---|
| voting_equal | 474.3 | 361.6 | 9.49 | 0.654 | 294 |
| random_forest | 474.6 | 363.6 | 9.34 | 0.653 | 294 |
| voting_weighted | 474.7 | 362.1 | 9.5 | 0.653 | 294 |
| lightgbm | 481.8 | 363.8 | 9.64 | 0.643 | 294 |
| xgboost | 485.1 | 375.8 | 9.87 | 0.638 | 294 |
| catboost | 497.8 | 380.5 | 9.97 | 0.618 | 294 |
| linear_regression | 506.5 | 379.1 | 9.67 | 0.605 | 294 |
| stacking_without_xgboost | 509.5 | 388.3 | 10.2 | 0.6 | 294 |
| stacking | 531.9 | 416.8 | 10.93 | 0.564 | 294 |
| naive | 569.9 | 429 | 10.89 | 0.5 | 294 |
| decision_tree | 578.5 | 426.1 | 10.63 | 0.485 | 294 |

## Test (refit on 1984-2019, predict 2020 onwards, used once)

| model | rmse | mae | mape_pct | r2 | n |
|---|---|---|---|---|---|
| xgboost | 714.5 | 491.4 | 15.14 | 0.435 | 319 |
| lightgbm | 731.6 | 510.5 | 15.66 | 0.408 | 319 |
| decision_tree | 732.5 | 541.9 | 15.92 | 0.407 | 319 |
| linear_regression | 734.3 | 523.6 | 16.25 | 0.404 | 319 |
| voting_weighted | 735.2 | 510 | 15.75 | 0.402 | 319 |
| voting_equal | 735.5 | 510.1 | 15.75 | 0.402 | 319 |
| catboost | 760.3 | 535.6 | 16.59 | 0.361 | 319 |
| random_forest | 763 | 535.1 | 16.44 | 0.356 | 319 |
| stacking_without_xgboost | 788 | 553.9 | 17.22 | 0.313 | 319 |
| naive | 789.7 | 586.2 | 16.94 | 0.31 | 319 |
| stacking | 800.7 | 567.2 | 17.63 | 0.291 | 319 |

## Test without the fertilizer-crisis seasons (Maha 2021/22, Yala 2022, Maha 2022/23)

| model | rmse | mae | mape_pct | r2 | n |
|---|---|---|---|---|---|
| xgboost | 446 | 333.2 | 9.05 | 0.766 | 245 |
| voting_weighted | 449.4 | 337.1 | 9.19 | 0.763 | 245 |
| voting_equal | 449.5 | 337.2 | 9.19 | 0.762 | 245 |
| linear_regression | 450.4 | 348.4 | 9.65 | 0.762 | 245 |
| lightgbm | 450.4 | 341 | 9.25 | 0.762 | 245 |
| catboost | 470.7 | 352.6 | 9.64 | 0.74 | 245 |
| random_forest | 476.7 | 363.2 | 9.86 | 0.733 | 245 |
| stacking_without_xgboost | 487.2 | 366.2 | 10.1 | 0.721 | 245 |
| stacking | 495.1 | 373.6 | 10.32 | 0.712 | 245 |
| decision_tree | 521.6 | 408 | 10.3 | 0.68 | 245 |
| naive | 583.5 | 433.1 | 11.21 | 0.6 | 245 |
