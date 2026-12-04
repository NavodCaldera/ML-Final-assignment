# Decision Log

Each decision made while building the project, with the reason, so every choice can be explained in the viva.

| # | Date | Decision | Why |
|---|---|---|---|
| D1 | 5 Dec 2026 | Change project from CBSL daily food prices to district paddy yield (PaddyCast LK) | The paddy data comes as clean official Excel tables (no PDF parsing), covers ~45 years × 25 districts × 2 seasons, links clearly to weather, and has published related work to compare against. |
| D2 | 5 Dec 2026 | Keep the existing repo `ML-Final-assignment` instead of creating a new `paddycast-lk` repo | The repo already existed with history; one repo keeps all commits in one place. |
| D3 | 5 Dec 2026 | Python 3.12 instead of 3.11 | 3.12 is installed locally and supported by every library used and by Streamlit Community Cloud. |
| D4 | 5 Dec 2026 | Commit the small raw source files (DCS Excel, NASA POWER JSON) | They total a few MB. Keeping them makes the dataset rebuildable even if the source websites change. |
| D5 | 5 Dec 2026 | Use the DCS 1979–2025 district series (8 Excel workbooks) instead of the per-season PDF reports | Same official figures, one file per variable and season, so no PDF parsing; covers 47 years instead of 20. |
| D6 | 5 Dec 2026 | "-" = missing in a Total column, but nil inside an irrigation breakdown; keep a breakdown only if its parts add up to the total (±2%) | 99% of rows add up within 0.03%, which confirms the reading; rows that do not add up are not trusted. |
| D7 | 5 Dec 2026 | A printed yield of 0 kg/ha is a "not reported" code → missing (flagged), never estimated | 21 war-year rows show 0 yield with positive production (e.g. Ampara Yala 1990: 125,100 t from 37,270 ha), which is impossible for a real 0. |
| D8 | 5 Dec 2026 | Keep the 25 districts as DCS reports them and add `scheme_areas_in_district` | The Udawalawe / Mahaweli H areas join their districts from Maha 2018/19 (footnote in every workbook). Splitting the scheme totals across districts would need invented proportions. |
| D9 | 5 Dec 2026 | `fertilizer_policy_shock` = Maha 2021/22, Yala 2022, Maha 2022/23 (not Yala 2021) | FAO GIEWS briefs (Mar 2022, Sep 2022, Jun 2023) say 2021 output was above average and name these three seasons; DCS national yields agree (Maha 2021/22 −37%). It is analysis-only: it is 1 only in test years, so no model could learn it. |
| D10 | 5 Dec 2026 | Model rows from `season_year` 1984; split train 1984–2013 / validation 2014–2019 / test 2020–2026 | 1984 is the first year with every feature group (irrigation split from 1983/84, weather from 1981). The split is 1,422 / 294 / 319 rows (70/14/16%) and keeps the most recent years as the test. |
| D11 | 5 Dec 2026 | One NASA POWER point per district; accept that 6 district pairs share a grid cell | The ~0.5° grid is coarser than the small wet-zone districts, and moving points would be arbitrary. Documented as a limitation; CHIRPS district averages are future work. |
| D12 | 5 Dec 2026 | Rainfall anomaly computed inside the model pipeline from training years only | A climatology computed from all years would leak test-year rainfall into training. |
| D13 | 5 Dec 2026 | Keep NASA POWER weather as specified, and document its rainfall drift instead of switching source | The EDA showed NASA POWER rainfall is not consistent over time for Sri Lanka (about 450 mm a year averaged over the district points in 1995–96, against 1,600–2,600 mm in most years since 2010). The build plan makes CHIRPS rainfall an optional step that needs the project owner's approval, so the drift is documented (DATA_CARD limitation 10). Rain features are judged only by validation error. |
