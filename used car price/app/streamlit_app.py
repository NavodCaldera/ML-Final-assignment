"""Is This Used Car Worth Buying? Streamlit app: fair price range, deal verdict, SHAP reasons and a tax what-if.

Run from the project root:   streamlit run app/streamlit_app.py
Set USED_CAR_MODELS_DIR to load the model artifacts from another folder than models/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # lets "import src..." work when Streamlit runs this file directly
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402  (ships with Streamlit, no extra requirement)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import utils  # noqa: E402
from src.app_logic.verdict import verdict  # noqa: E402
from src.app_logic.what_if import what_if_curve  # noqa: E402
from src.config import MILEAGE_MAX, MIN_YOM, MODELS_DIR, SCRAPE_YEAR  # noqa: E402
from src.models.intervals import predict_range  # noqa: E402

LINKS = {
    "GitHub repository": "https://github.com/NavodCaldera/ML-Final-assignment/tree/main/used%20car%20price",
    "Published dataset (Kaggle)": "https://www.kaggle.com/datasets/navodcaldera/sri-lanka-used-car-asking-prices-2026",
    "Dataset copy, data card and tax table (GitHub)":
        "https://github.com/NavodCaldera/ML-Final-assignment/tree/main/used%20car%20price/data/processed",
}
LIMITATIONS = [
    "Prices are **asking prices**, not sale prices.",
    "The description flags (one owner, agent maintained, accident free...) are unverified seller claims; accidents "
    'are only captured as "claims accident-free".',
    "The excise estimate covers excise for an equivalent new import, not every tax or fee.",
    "The tax what-if shows associations learned across cars, not a proven causal effect.",
    "A single scrape snapshot: no long time series, so the model must be retrained as the market moves.",
    "Paint and interior condition need photos, which are out of scope.",
    "Only 13 car models, made in 2000 or later; motorbikes, three-wheelers and commercial vehicles are not covered.",
    "The newest imports (2021 onwards) have few training cars, so their ranges are less certain.",
]
WHAT_IF_CAPTION = (
    "Scenario estimate: the model learns how prices relate to tax across cars. It is not a proven causal effect."
)
VERDICT_BOX = {"Good deal": st.success, "Fair": st.info, "Overpriced": st.warning, "Suspiciously cheap": st.error}
BLUE, ORANGE, GREY, GREEN, RED = "#1565C0", "#E66100", "#9E9E9E", "#2E7D32", "#C62828"

st.set_page_config(page_title="Is this used car worth buying?", page_icon="🚗", layout="wide")


@st.cache_resource
def get_artifacts(models_dir: str) -> dict:
    return utils.load_artifacts(models_dir)


@st.cache_data(show_spinner=False)
def get_explanation(models_dir: str, X: pd.DataFrame) -> pd.DataFrame:
    return utils.explanation_frame(get_artifacts(models_dir)["models"]["q50"], X)


def rs(value: float) -> str:
    return f"Rs. {value:,.0f}"


def render_about(art: dict) -> None:
    st.subheader("About this app")
    st.markdown(
        "The app estimates a **fair price range** for a used car in Sri Lanka from listings on "
        "[riyasewana.com](https://riyasewana.com) and [ikman.lk](https://ikman.lk), and compares the asking price "
        "with it. The middle value comes from the tuned CatBoost model chosen on validation. The range is the 10th "
        "to 90th percentile of what similar cars are listed for (CatBoost quantile models, widened by a conformal "
        "offset from validation data)."
    )
    st.markdown(
        "**Data source and publishing.** Listing data comes from riyasewana.com and ikman.lk (credited as the "
        "sources). Only structured facts are kept and published (make, model, year, mileage, engine, fuel, gearbox, "
        "town, price "
        "and a hashed listing ID): no titles, descriptions, photos or seller details. If you own content on the "
        "site and want it removed from the dataset, open an issue on the GitHub repository and it will be taken down."
    )
    metrics = art.get("metrics") or {}
    test, intervals = metrics.get("test"), metrics.get("intervals")
    if test or intervals:
        st.markdown("**How accurate is it?** (held-out test cars)")
        app_test = (metrics.get("app_model") or {}).get("test") or {}
        rows = {f"this app's model: {k}": v for k, v in app_test.items() if isinstance(v, int | float)}
        rows |= {f"best model ({metrics.get('chosen', 'chosen')}): {k}": v
                 for k, v in (test or {}).items() if isinstance(v, int | float)}
        rows |= {f"interval {k}": v for k, v in (intervals or {}).items() if isinstance(v, int | float)}
        st.dataframe(pd.DataFrame({"metric": list(rows), "value": list(rows.values())}), hide_index=True)
    st.markdown("**Limitations**\n" + "\n".join(f"- {item}" for item in LIMITATIONS))
    st.markdown(
        "**Links**\n"
        + "\n".join(f"- {name}: {f'[link]({url})' if url else 'link coming soon'}" for name, url in LINKS.items())
    )
    st.caption("CM3720 Machine Learning coursework, University of Moratuwa. Not financial advice.")


models_dir = os.environ.get(utils.MODELS_DIR_ENV) or str(MODELS_DIR)
art = get_artifacts(models_dir)

st.title("🚗 Is this used car worth buying?")
st.caption("A fair price range, a verdict on the asking price, the reasons behind the price, and a tax what-if.")

if not art["ready"]:
    st.error(
        "The price model is not trained yet: missing " + ", ".join(art["missing"]) + f" in `{art['models_dir']}`. "
        "Run the training pipeline first (see the README)."
    )
    render_about(art)
    st.stop()

models, stats, specs, tax_table = art["models"], art["train_stats"], art["specs"], art["tax_table"]

# --------------------------------------------------------------------------------------------------------------
# Sidebar: the car and its asking price
# --------------------------------------------------------------------------------------------------------------
st.sidebar.header("The car")
make_models = stats["make_models"]
make = st.sidebar.selectbox("Make", sorted(make_models), key="make")
model = st.sidebar.selectbox("Model", sorted(make_models[make]), key="model")
condition = st.sidebar.selectbox(
    "Condition", stats["conditions"], key="condition", format_func=lambda c: c.replace("_", " ").capitalize()
)
yom = st.sidebar.slider(
    "Year of manufacture", MIN_YOM, SCRAPE_YEAR, min(max(2015, stats["yom_min"]), stats["yom_max"]), key="yom"
)
mileage = st.sidebar.number_input("Mileage (km)", 0, MILEAGE_MAX, 80_000, step=5_000, key="mileage")
default_cc = int(stats.get("engine_cc_by_model", {}).get(model, 1000))
engine_cc = st.sidebar.number_input("Engine (cc)", 600, 4000, default_cc, step=50, key=f"cc-{model}")

spec = specs[(specs["make"] == make) & (specs["model"] == model)]
fuel_override = spec["fuel_override"].iloc[0] if len(spec) else ""
if fuel_override:
    fuel = fuel_override
    st.sidebar.caption(f"Fuel: **{fuel}** (every {model} is a {fuel}).")
else:
    fuel = st.sidebar.selectbox(
        "Fuel", stats.get("fuel_types", ["petrol", "hybrid"]), key="fuel", format_func=str.capitalize
    )
transmission = st.sidebar.selectbox(
    "Transmission", stats["transmissions"], key="transmission", format_func=str.capitalize
)
town = "other"  # not a model input since D62; kept so older saved models still get the column
if "town" in art["feature_list"]:
    town = st.sidebar.selectbox(
        "Town", [*stats["towns"], "other"], key="town",
        format_func=lambda t: "Other / not listed" if t == "other" else t,
    )

st.sidebar.header("The asking price")
asking = st.sidebar.number_input(
    "Asking price (LKR, full rupees)", min_value=0, max_value=500_000_000, value=None, step=50_000, key="asking",
    placeholder="e.g. 7500000", help="Type the full price in rupees: 75 lakhs = 7,500,000.",
)  # fmt: skip
if asking:
    st.sidebar.caption(f"= {asking / 100_000:,.2f} lakhs ({rs(asking)})")
description = st.sidebar.text_area(
    "Listing description (optional)", key="description", height=100,
    help="Paste the seller's text. The app looks for claims such as 'one owner' or 'agent maintained'. "
    "It is not stored.",
)  # fmt: skip

inputs = {
    "make": make, "model": model, "condition": condition, "yom": yom, "mileage_km": mileage,
    "engine_cc": engine_cc, "fuel_type": fuel, "transmission": transmission, "town": town,
    "description": description,
}  # fmt: skip
row = utils.build_row(inputs, specs, tax_table)
X = utils.model_input(row, art["feature_list"])
rng = predict_range(models, X).iloc[0]
q10, q50, q90 = float(rng["q10"]), float(rng["q50"]), float(rng["q90"])

tab_worth, tab_why, tab_tax, tab_about = st.tabs(["Worth buying?", "Why this price", "Tax what-if", "About"])

# --------------------------------------------------------------------------------------------------------------
# Worth buying?
# --------------------------------------------------------------------------------------------------------------
with tab_worth:
    st.subheader(f"{yom} {make} {model}, {mileage:,} km")
    for warning in utils.out_of_range(row, stats):
        st.warning(warning)
    c1, c2, c3 = st.columns(3)
    c1.metric("Low end (10th percentile)", rs(q10))
    c2.metric("Typical price", rs(q50))
    c3.metric("High end (90th percentile)", rs(q90))

    points = [{"what": "Fair range", "low": q10, "high": q90}]
    bar = (
        alt.Chart(pd.DataFrame(points))
        .mark_bar(height=26, color="#BBDEFB")
        .encode(x=alt.X("low:Q", title="Price (LKR)", axis=alt.Axis(format=",.0f")), x2="high:Q")
    )
    marks = pd.DataFrame(
        [{"label": "Typical", "price": q50, "color": BLUE}]
        + ([{"label": "Asking price", "price": float(asking), "color": ORANGE}] if asking else [])
    )
    ticks = (
        alt.Chart(marks)
        .mark_tick(thickness=4, size=40)
        .encode(
            x="price:Q",
            color=alt.Color("color:N", scale=None),
            tooltip=["label", alt.Tooltip("price:Q", format=",.0f")],
        )
    )
    labels = (
        alt.Chart(marks)
        .mark_text(dy=-28, fontSize=13)
        .encode(x="price:Q", text="label:N", color=alt.Color("color:N", scale=None))
    )
    st.altair_chart((bar + ticks + labels).properties(height=110), width="stretch")

    if not asking:
        st.info("Enter the asking price in the sidebar to get a verdict.")
    else:
        try:
            result = verdict(float(asking), q10, q50, q90)
        except ValueError as err:
            st.error(f"Cannot judge this price: {err}")
        else:
            VERDICT_BOX[result.label](f"**{result.label}**: {result.detail}")
    st.caption(
        "The range is where 8 in 10 similar listings fall. It is based on asking prices, not sale prices, and "
        "cannot see paint, interior or accident damage: always inspect the car."
    )

# --------------------------------------------------------------------------------------------------------------
# Why this price
# --------------------------------------------------------------------------------------------------------------
with tab_why:
    st.subheader("What moves this car's price")
    expl = get_explanation(models_dir, X)
    st.markdown("\n".join(f"- {line}" for line in utils.explain_in_words(expl, top=5, prediction_lkr=q50)))
    st.caption(
        f"SHAP values of the CatBoost model. Each amount is how much the typical price ({rs(q50)}) would change if "
        "that factor alone were taken away, compared with an average car in the data. Effects multiply, so the "
        "amounts do not add up exactly."
    )
    top = expl.reindex(expl["shap"].abs().sort_values(ascending=False).index[:8]).copy()
    top["effect_lkr"] = q50 * (1 - np.exp(-top["shap"].astype(float)))  # same rule as explain_in_words
    top["factor"] = [utils.describe_feature(f, v) for f, v in zip(top.index, top["value"], strict=True)]
    chart = (
        alt.Chart(top[["factor", "effect_lkr"]])
        .mark_bar()
        .encode(
            x=alt.X("effect_lkr:Q", title="Effect on the typical price (LKR)", axis=alt.Axis(format=",.0f")),
            y=alt.Y("factor:N", sort=None, title=None),
            color=alt.condition("datum.effect_lkr >= 0", alt.value(GREEN), alt.value(RED)),
            tooltip=["factor", alt.Tooltip("effect_lkr:Q", format=",.0f")],
        )
    )
    st.altair_chart(chart.properties(height=36 * len(top)), width="stretch")

# --------------------------------------------------------------------------------------------------------------
# Tax what-if
# --------------------------------------------------------------------------------------------------------------
with tab_tax:
    st.subheader("What if the excise rate changed?")
    curve = what_if_curve(models, X, tax_table)
    if curve is None:
        st.warning(
            "Tax rate not verified for this car: no checked gazette excise rate covers this fuel type and engine "
            "size yet, so the app does not guess (it never treats an unknown tax as zero)."
        )
    else:
        change = st.select_slider(
            "Change in the excise rate", options=list(range(-30, 51, 10)), value=0, key="excise_change",
            format_func=lambda p: f"{p:+d}%",
        )  # fmt: skip
        base = curve.loc[(curve["factor"] - 1.0).abs().idxmin()]
        now = curve.loc[(curve["factor"] - (1 + change / 100)).abs().idxmin()]
        c1, c2 = st.columns(2)
        c1.metric("Excise for this kind of car", rs(now["excise_estimate_lkr"]),
                  f"{now['excise_estimate_lkr'] - base['excise_estimate_lkr']:+,.0f}", delta_color="off")  # fmt: skip
        c2.metric("Typical price", rs(now["q50"]), f"{now['q50'] - base['q50']:+,.0f}")
        st.caption(f"Range at this rate: {rs(now['q10'])} to {rs(now['q90'])}.")
        plot = curve.assign(change=(curve["factor"] - 1) * 100)
        band = alt.Chart(plot).mark_area(opacity=0.25, color=BLUE).encode(
            x=alt.X("change:Q", title="Change in the excise rate (%)"),
            y=alt.Y("q10:Q", title="Price (LKR)", axis=alt.Axis(format=",.0f")), y2="q90:Q",
        )  # fmt: skip
        line = alt.Chart(plot).mark_line(point=True, color=BLUE).encode(x="change:Q", y="q50:Q")
        st.altair_chart((band + line).properties(height=280), width="stretch")
    st.caption(WHAT_IF_CAPTION)

with tab_about:
    render_about(art)
