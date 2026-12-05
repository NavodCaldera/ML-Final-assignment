# Is This Used Car Worth Buying?

**A tax-aware fair-value and deal checker for Sri Lanka's used car market**
CM3720 Machine Learning: individual final assignment.

> Status: **planning**. The build plan is in [docs/PLAN.md](docs/PLAN.md), the choices made so far and their reasons
> are in [docs/DECISIONS.md](docs/DECISIONS.md), and the comparison with earlier work is in
> [docs/RELATED_WORK.md](docs/RELATED_WORK.md). Coding agents start with [CLAUDE.md](CLAUDE.md).

| | |
|---|---|
| Live app | *link added after deployment* |
| Dataset | *link added after upload* |
| Data card | *DATA_CARD.md, added with the dataset* |

## The idea

Enter a used car's details and its asking price. The app:

1. estimates a **fair price range** for that car,
2. gives a verdict: **Good deal / Fair / Overpriced / Suspiciously cheap**,
3. explains **why** the car is worth that much (SHAP),
4. shows how the car's value could move if **import excise** changed (a what-if tool based on the 2025 gazette
   rates).

The model is trained on used car listings scraped from Sri Lankan sites after vehicle imports reopened in February 2025.
It compares tuned CatBoost and LightGBM models and an ensemble of the two against simple baselines.
