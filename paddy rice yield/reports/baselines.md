# Baseline results

Validation (fit on 1984-2013, predict 2014-2019):

| model | rmse | mae | mape_pct | r2 | n |
|---|---|---|---|---|---|
| linear_regression | 506.5 | 379.1 | 9.67 | 0.605 | 294 |
| naive | 569.9 | 429 | 10.89 | 0.5 | 294 |
| decision_tree | 578.5 | 426.1 | 10.63 | 0.485 | 294 |

Test (refit on 1984-2019, predict 2020 onwards):

| model | rmse | mae | mape_pct | r2 | n |
|---|---|---|---|---|---|
| decision_tree | 732.5 | 541.9 | 15.92 | 0.407 | 319 |
| linear_regression | 734.3 | 523.6 | 16.25 | 0.404 | 319 |
| naive | 789.7 | 586.2 | 16.94 | 0.31 | 319 |
