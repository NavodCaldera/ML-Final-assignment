# Data Card: Sri Lanka District Paddy Yield and Seasonal Weather (1979–2026)

**File:** `data/processed/paddy_district_season.csv` · **Rows:** 2,375 · **Columns:** 38 · **Districts:** 25 ·
**Seasons:** Maha 1978/79–2025/26 and Yala 1979–2025 · **Rows with a yield:** 2,274

## Description

One row per **district × season × year** for all 25 districts of Sri Lanka. Each row has the official average paddy
yield (kg per hectare) with the sown extent and its irrigation mix, the yields of earlier seasons, and the weather
during the season. The table is a complete panel: a district-season with no official figure is still a row, with
missing values, so gaps are visible rather than hidden.

It was built for **PaddyCast LK**, a machine-learning project that predicts district paddy yield before the
official figures are published. It can also be used to study how weather, irrigation and policy shocks affect rice
yields in Sri Lanka.

## Sources

| Source | What it provides | Link | Terms |
|---|---|---|---|
| Department of Census and Statistics (DCS), Sri Lanka: Paddy Statistics | Sown extent (by major / minor irrigation and rainfed), harvested extent, average yield and production, by district and season | https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics | Published openly on the DCS website. Credit DCS as the original source, and check DCS's terms before any commercial use. |
| NASA POWER (Prediction Of Worldwide Energy Resources), monthly point API, agroclimatology community | Monthly rain, temperature, humidity, solar radiation and wind at one point per district | https://power.larc.nasa.gov | Free and open. NASA asks users to state that the data come from the NASA Langley Research Center POWER Project, funded through the NASA Earth Science / Applied Science Program. |

The eight DCS Excel workbooks and the 25 NASA POWER responses used here are kept unchanged in `data/raw/`. A
`manifest.json` in each folder records the download time and a SHA-256 hash or size for each file. The whole dataset
can be rebuilt with `python -m src.data.fetch_dcs`, `python -m src.data.fetch_weather` and
`python -m src.data.build_dataset`.

**Licence of this compiled dataset:** CC BY 4.0 for the compilation and the derived columns (cleaning, merging,
engineered features), on condition that DCS and NASA POWER are credited as above. The underlying figures remain the
work of DCS and NASA.

## How it was made

1. **DCS tables** (`src/data/fetch_dcs.py`). The parser finds the table layout from the content: the header row,
   name column and season blocks. It checks the unit text in each title row (yield in kg/ha, extents in hectares,
   production in '000 t, converted to t). Season years are checked against column position, which also fixed two
   header typos: "2000/2021" for 2020/21 and "198" for 1980. District spellings are harmonised to 25 names
   (e.g. KILLINOCHCHI / KILINOCHCHIYA → Kilinochchi). The national total, "highland paddy" and two irrigation-scheme
   rows are separated from the districts.
2. **Missing-value codes.** "-" means *not available* in a Total column but *nil* inside an irrigation breakdown,
   for example a district with no major irrigation schemes. A breakdown is kept only when Major + Minor + Rainfed
   adds up to the Total within 2%; 99% of rows match within 0.03%. A yield of **0 kg/ha** appears in 21 war-year
   rows, most of which still show a positive production (Ampara Yala 1990, for example, shows 37,270 ha harvested
   and 125,100 t produced). It is therefore a "not reported" code: it is set to missing, never estimated, and
   `yield_zero_in_source` marks those rows.
3. **Weather** (`src/data/fetch_weather.py`). Monthly values are summed or averaged over fixed season windows:
   **Maha = October (previous year) to March**, **Yala = April to September**. A window with any month missing gets
   no aggregate.
4. **Merge and features** (`src/data/build_dataset.py`). Rows are joined on district, season and `season_year`.
   History features use only *earlier* seasons, and the code checks this.

**Season labelling:** `season_year` is the **harvest year**. Maha 2019/20 is planted around October 2019 and
harvested in early 2020, so it has `season_year = 2020` and `season_label = "2019/2020"`. In time order, Maha of a
year comes before Yala of the same year.

**District coordinates:** one representative point per district, at the approximate centre of the district. For
large districts it is moved towards the main paddy area. The points are listed in `src/config.py`.

## Columns

Type: `str` text, `int` integer, `float` decimal, `bool` True/False. "Model feature" = used by the PaddyCast LK model.

| Column | Type | Unit | Description | Source | Model feature |
|---|---|---|---|---|---|
| `district` | str | | District name (25 districts, harmonised spelling) | DCS | yes |
| `province` | str | | Province of the district | config | no |
| `agro_zone` | str | | Approximate dominant agro-climatic zone of the district's paddy land: Wet / Intermediate / Dry | config | yes |
| `season` | str | | `Maha` (main season, Oct–Mar) or `Yala` (second season, Apr–Sep) | DCS | yes |
| `season_year` | int | year | Harvest year of the season | DCS | yes (trend) |
| `season_label` | str | | Season as written by DCS, e.g. `2019/2020` (Maha) or `2020` (Yala) | DCS | no |
| **`yield_kg_per_ha`** | float | kg/ha | **Target.** Average paddy yield per net harvested hectare | DCS | target |
| `sown_extent_ha` | float | ha | Gross extent sown | DCS | via log |
| `log_sown_extent` | float | ln(ha) | ln(1 + sown_extent_ha) | derived | yes |
| `sown_change_ratio` | float | ratio | Sown extent ÷ sown extent of the same season last year (farmers sow less when water is short) | derived | yes |
| `sown_major_ha`, `sown_minor_ha`, `sown_rainfed_ha` | float | ha | Sown extent under major irrigation, minor irrigation and rainfed (available from 1983/84) | DCS | via shares |
| `share_major_irrigation`, `share_minor_irrigation`, `share_rainfed` | float | 0–1 | Shares of the sown extent (the rainfed share is left out of the model because the three add up to 1) | derived | major, minor |
| `prev_same_season_yield` | float | kg/ha | Yield of the same district and season one year earlier | derived | yes |
| `prev_season_yield` | float | kg/ha | Yield of the season just before, in time order (Maha → previous Yala; Yala → Maha of the same year) | derived | yes |
| `rolling3_same_season_yield` | float | kg/ha | Mean of the last three same-season yields (needs at least one) | derived | yes |
| `rain_total_mm` | float | mm | Rain over the six window months | NASA POWER (PRECTOTCORR) | yes |
| `rain_early_mm`, `rain_mid_mm`, `rain_late_mm` | float | mm | Rain in window months 1–2, 3–4 and 5–6 | NASA POWER | yes |
| `dry_months` | int | count 0–6 | Window months with less than 50 mm of rain (dry-spell proxy) | derived | yes |
| `t2m_mean_c` | float | °C | Mean air temperature at 2 m | NASA POWER (T2M) | yes |
| `t2m_max_mean_c` | float | °C | Season average of each month's **hottest hour** (for monthly data, POWER's T2M_MAX is the monthly extreme, not the average daily maximum) | NASA POWER | yes |
| `t2m_min_mean_c` | float | °C | Season average of each month's **coldest hour** | NASA POWER | yes |
| `rh2m_mean_pct` | float | % | Mean relative humidity at 2 m | NASA POWER | yes |
| `solar_mean_mj_m2_day` | float | MJ/m²/day | Mean daily all-sky solar radiation at the surface (from 1984) | NASA POWER | yes |
| `ws2m_mean_m_s` | float | m/s | Mean wind speed at 2 m | NASA POWER | yes |
| `weather_months` | int | count | Window months with rain data (6 = complete) | derived | no (QA) |
| `scheme_areas_in_district` | int | 0/1 | 1 when the district figures include the Udawalawe and Mahaweli System H scheme areas (Maha 2010/11 and from Maha 2018/19 / Yala 2019). Before that DCS reported these areas separately, so the districts exclude them. | derived from DCS | yes |
| `fertilizer_policy_shock` | int | 0/1 | 1 for seasons hit by the 2021 agrochemical import ban and the shortage after it: Maha 2021/22, Yala 2022, Maha 2022/23 (FAO GIEWS briefs, see below) | FAO GIEWS | no (analysis only) |
| `irrigation_split_ok` | bool | | True when the irrigation breakdown adds up to the total | derived | no (QA) |
| `yield_zero_in_source` | bool | | True when DCS printed a 0 yield (a "not reported" code), now missing | derived | no (QA) |
| `harvested_extent_ha` | float | ha | Gross extent harvested. **Known only after harvest.** | DCS | **never (leakage)** |
| `production_mt` | float | tonnes | Paddy production, as published. **Known only after harvest.** Check `production_reliable` before using it for a district: in 22 Maha seasons the figures sit against the wrong districts (limitation 7). | DCS | **never (leakage)** |
| `production_reliable` | bool | | True only when `production_mt` matches harvested extent × yield (ratio 0.5–1.2) **and** its season is not one of the 22 Maha seasons whose district figures are mismatched. False also when production or yield is missing or zero, because then it cannot be checked. | derived | **never** (QA) |

The model also computes `rain_anomaly_pct`, the season's rainfall versus that district's normal for the season.
It is computed inside the model pipeline from the *training* years only, so it is not stored in the CSV.

### Fertilizer-shock seasons: evidence (FAO GIEWS country briefs, Sri Lanka)

- 3 Mar 2022: 2021 paddy output was above average, so **Yala 2021 was not hit**. Shortages of agrochemicals reduced
  the yields of the 2022 main Maha crop (Maha 2021/22).
- 27 Sep 2022: "Between May and November 2021, an import ban on agrochemicals was in place". After it was lifted,
  "a severe shortage and high prices of agrochemicals" cut 2022 paddy output by about 40% (Maha 2021/22 and Yala
  2022).
- 16 Jun 2023: yields of the 2022/23 Maha crop were "mainly affected by the inadequate availability of fertilizers".

## Missing data

| Column group | Missing rows (of 2,375) | Why |
|---|---|---|
| `yield_kg_per_ha` | 101 | Jaffna Yala (42 of 47 seasons: little paddy is grown there in Yala); Kilinochchi before 2010; Northern and Eastern districts during the civil war (mainly 1984–1998). Also 16 "0" codes turned to missing. **The target is never imputed.** |
| Irrigation breakdown and shares | 336–337 | No breakdown before 1983/84; a few rows whose parts do not add up |
| Weather (except solar) | 125 | Seasons before the weather record (Maha 1978/79–1980/81, Yala 1979–1980) |
| `solar_mean_mj_m2_day` | 275 | Solar data start in 1984 |
| History features | 103–150 | First seasons of the record and seasons after a gap |

Modelling uses the 2,035 rows from `season_year` 1984 on that have a yield. Tree models handle the remaining
missing values natively; linear baselines use median imputation fitted on the training years.

## Known limitations

1. **Small sample.** About 2,000 modelling rows. District effects and rare shocks (droughts, the 2021–22 fertilizer
   crisis) appear only a few times.
2. **Point weather versus district area.** One point per district on NASA POWER's coarse grid (about 0.5° × 0.625°
   for weather, about 1° for solar). Six pairs of neighbouring districts fall in the same grid cell and have
   **identical weather**: Colombo/Gampaha, Kandy/Matale, Kegalle/Nuwara Eliya, Badulla/Monaragala,
   Batticaloa/Polonnaruwa and Vavuniya/Mullaitivu. Solar radiation has only 8 distinct series. Reanalysis rain also
   smooths out mountain rainfall in the wet zone. Rainfall averaged over district boundaries (e.g. CHIRPS) would be
   better.
3. **Fixed season windows.** Real planting dates differ by district and year, so some weather from outside the
   real growing period is included.
4. **Civil-war gaps.** Northern and Eastern districts have missing or unreliable figures in parts of 1983–2009.
5. **Reporting change.** The Udawalawe and Mahaweli System H scheme areas were reported separately until Maha
   2017/18 and Yala 2018 (and included in Maha 2010/11). From then on they are inside their districts, which shifts
   the level of the districts that contain them. `scheme_areas_in_district` marks this.
6. **Policy and economic shocks.** The 2021 agrochemical ban and the 2022 economic crisis lowered yields far more
   than weather would suggest. They are flagged but cannot be learned, because no training year is like them.
7. **Survey estimates and mismatched production figures.** DCS yields come from crop-cutting surveys and carry
   sampling error. DCS computes production from the *net* harvested extent, but the tables give *gross* extents, so
   production is usually about 0.88 × harvested × yield (about 0.56 in Nuwara Eliya, probably because its terraced
   fields lose more area to bunds).
   - **In 22 Maha seasons (1978/79–1982/83 and 2008/09–2024/25) the district production figures in the DCS Maha
     production workbook sit against the wrong district names.** As printed, a typical figure is off from harvested
     extent × yield by a factor of 1.3–2.2 (the median in each season). Sorted by size, the published and the
     expected figures agree to within 3–10%, about as closely as other seasons do as printed. Where all 25
     districts are present (from Maha 2010/11), the totals agree too. So they are the right numbers on the wrong
     rows. For Maha 2015/16, for example, the figure printed for Ampara, one of the largest paddy districts, is
     36,660 t (harvested extent × yield suggests about 318,000 t), and the one printed for Kilinochchi is
     344,770 t (about 85,000 t expected).
   - Production is kept exactly as published, because the correct order cannot be proved from the tables.
     `production_reliable` is False for every district in those seasons, for 3 other rows that do not match (Maha
     1983/84 Mullaitivu and Puttalam, Maha 1984/85 Vavuniya), and wherever production or yield is missing.
   - For district production in those seasons, use `harvested_extent_ha × yield_kg_per_ha × 0.88 / 1000` (tonnes)
     instead. The model never uses production, so none of its results are affected.
8. **Agro-zone labels are approximate.** Many districts span two zones.
9. **Source data error kept as published:** Puttalam Maha 1983/84 shows a harvested extent larger than the sown
   extent.
10. **NASA POWER rainfall is not consistent over time.** Averaged over the 25 district points, the yearly total is
    only 411 mm in 1995 and 496 mm in 1996, around 1,000–1,300 mm in most other years before 2005, and
    mostly 1,600–2,600 mm since 2010. Colombo, for example, gets about 800 mm in 1995 and about 3,000 mm in 2023. A rise
    this large is unlikely to be only real weather. It probably reflects changes over time in the observations
    behind the MERRA-2 reanalysis, which NASA POWER's rainfall comes from. Compared with the 1984–2013 normal, the
    mean rain anomaly is +25% in 2014–2019 and +56% in 2020–2026. Humidity shows the same pattern on a smaller
    scale: the yearly mean is 72.9% in 1995–96, 78.3% over 1984–2004 and 82.1% since 2010. Solar radiation and the
    long-run temperature mean stay stable. Use the rain and humidity columns with care, especially across decades.
    Gauge-calibrated rainfall such as CHIRPS would fix this.
11. **Yala 2025 may be preliminary.** In the source workbook the Yala 2025 yields are unrounded, while every
    earlier season is a whole number. The workbooks carry no "provisional" note, so the figures are kept as
    published. DCS may revise them.

## Intended use

Education and research on district-level paddy yield, weather effects and forecasting methods, including as a
baseline for time-aware machine learning. **Not** a replacement for official DCS statistics or the Department of
Agriculture's crop forecasts.

## Citation

> PaddyCast LK dataset (2026). Sri Lanka district paddy yield and seasonal weather, 1979–2026. Compiled from
> Department of Census and Statistics, Sri Lanka (Paddy Statistics) and NASA Langley Research Center POWER Project
> data. https://github.com/NavodCaldera/ML-Final-assignment/tree/main/paddy%20rice%20yield
