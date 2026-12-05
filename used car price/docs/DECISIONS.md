# Decision Log

Each decision made while planning and building the project, with the reason, so every choice can be explained in the
viva. Add new rows at the bottom; never rewrite old ones (add a new row that replaces an old one instead).

| # | Date | Decision | Why |
|---|---|---|---|
| D1 | 5 Dec 2026 | Topic: "Is This Used Car Worth Buying?", a fair-value and deal checker for used cars in Sri Lanka | The brief needs a local dataset and an app users can try. Plenty of listings are available, the price is driven by non-linear effects and high-cardinality categoricals (which favour CatBoost / LightGBM over the baselines), and it is a real problem after the 2020–2025 import ban. |
| D2 | 5 Dec 2026 | Frame the output as a buying decision (range + verdict), not only a price | Earlier Sri Lankan work (Jayadeera & Jayamanne, 2019) already predicts a single "fair price". A range, a verdict and an explanation are new, and more useful to a buyer. |
| D3 | 5 Dec 2026 | Make the model tax-aware with an `excise_estimate_lkr` feature built from the 2025 gazette excise schedules | Excise varies by engine cc / motor kW, fuel type and age, so even one snapshot of listings has cross-sectional variation in tax burden that the model can learn from. Tax and the import ban are the main things that distort Sri Lankan used car prices, and no earlier project models them. |
| D4 | 5 Dec 2026 | Scope: used passenger cars only, about 20 frequently listed models; petrol, hybrid and EV | It is the largest segment, the one hit hardest by the import ban, and its excise maps cleanly to listing fields. Limiting the models keeps enough rows per model (Pudaruth, 2014 found small datasets give poor accuracy). Bikes, three-wheelers and commercial vehicles have different tax rules and are future work. |
| D5 | 5 Dec 2026 | Target is log(asking price) | Prices span about 30×; a log target makes errors relative and stops expensive cars dominating the loss. |
| D6 | 5 Dec 2026 | Remove duplicate listings and split by duplicate group | The same car is often reposted or listed on two sites. A random split would put copies in both train and test and inflate the scores. |
| D7 | 5 Dec 2026 | LightGBM with monotonic constraints (excise ↑, year ↑, mileage ↓) | The tax what-if must not give nonsense such as a tax rise lowering a car's value. The constraints also match domain knowledge, and they act as regularisation. |
| D8 | 5 Dec 2026 | Present the tax what-if as a scenario estimate, not a causal effect | The model learns the association between tax burden and price across cars. A real market reaction also depends on supply and timing. |
| D9 | 5 Dec 2026 | Core path first (one riyasewana snapshot → models → app → deploy); ikman, CBSL, customs, weekly rescrape and the market monitor are stretch goals | The deadline is close, and deployment is a pass/fail requirement. |
