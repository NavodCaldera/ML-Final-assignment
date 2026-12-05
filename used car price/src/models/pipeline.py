"""The whole modelling stage in one command:

    baselines -> tune -> train (choice on validation, single test score) -> ablation -> intervals -> SHAP

then reports/results.md is rewritten from the JSON files in models/.

Run from the project folder (after python -m src.data.build_dataset):
    python -m src.models.pipeline                                        # 40 CatBoost + 60 LightGBM trials
    python -m src.models.pipeline --trials-catboost 3 --trials-lightgbm 3   # quick smoke run
    python -m src.models.pipeline --skip-tuning                          # reuse models/tuning_results.json
"""

from __future__ import annotations

import argparse
import time

from src.models.tune import DEFAULT_TRIALS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the full modelling stage.")
    parser.add_argument("--trials-catboost", type=int, default=DEFAULT_TRIALS["catboost"])
    parser.add_argument("--trials-lightgbm", type=int, default=DEFAULT_TRIALS["lightgbm"])
    parser.add_argument("--skip-tuning", action="store_true", help="reuse the saved models/tuning_results.json")
    args = parser.parse_args(argv)

    from src.explain import shap_analysis
    from src.models import ablation, baselines, intervals, train, tune
    from src.models.evaluate import write_results_md

    steps = [("baselines", baselines.main)]
    if not args.skip_tuning:
        tune_args = ["--trials-catboost", str(args.trials_catboost), "--trials-lightgbm", str(args.trials_lightgbm)]
        steps.append(("tune", lambda: tune.main(tune_args)))
    steps += [("train", train.main), ("ablation", ablation.main), ("intervals", intervals.main),
              ("shap_analysis", shap_analysis.main)]  # fmt: skip
    for name, step in steps:
        start = time.time()
        print(f"\n=== {name} ===")
        step()
        print(f"=== {name} done in {time.time() - start:.0f}s ===")
    write_results_md()
    print("\nreports/results.md written from models/*.json")


if __name__ == "__main__":
    main()
