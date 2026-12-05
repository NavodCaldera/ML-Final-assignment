"""PaddyCast LK: Streamlit app to predict a Sri Lankan district's paddy yield for a Maha or Yala season.

Run from the project root:   streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # lets "import src..." work when Streamlit runs this file directly
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app import utils  # noqa: E402
from src.config import DISTRICT_NAMES, DISTRICTS, FIGURES_DIR, TARGET, VAL_END_YEAR  # noqa: E402
from src.explain.shap_analysis import explanation  # noqa: E402

LINKS = {
    "GitHub repository": "https://github.com/NavodCaldera/ML-Final-assignment/tree/main/paddy%20rice%20yield",
    "Dataset (Kaggle)": None,  # filled in after upload
    "Dataset (Hugging Face)": None,
}
BLUE, ORANGE, GREY, RED = "#257de0", "#f47230", "#c2c2c2", "#ec4647"
SEASON_COLOR = {"Maha": BLUE, "Yala": ORANGE}
MODEL_NAMES = {
    "stacking": "Stacking ensemble (LightGBM + CatBoost + XGBoost + Random Forest, RidgeCV meta-model)",
    "stacking_without_xgboost": "Stacking ensemble (LightGBM + CatBoost + Random Forest, RidgeCV meta-model)",
    "voting_weighted": "Weighted voting ensemble (LightGBM + CatBoost + XGBoost + Random Forest)",
    "voting_equal": "Voting ensemble (LightGBM + CatBoost + XGBoost + Random Forest)",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
}

st.set_page_config(page_title="PaddyCast LK", page_icon="🌾", layout="wide")


@st.cache_resource
def get_model():
    return utils.load_model()


@st.cache_data
def get_reference():
    return utils.load_reference()


@st.cache_data
def get_metrics():
    return utils.load_metrics()


try:
    model, ref, metrics = get_model(), get_reference(), get_metrics()
except FileNotFoundError as err:
    st.error(f"Model or data file missing ({err}). Run the training pipeline first (see README).")
    st.stop()
data = ref["data"]

# --------------------------------------------------------------------------------------------------------------
# Sidebar: what to predict and this season's conditions
# --------------------------------------------------------------------------------------------------------------
next_season, next_year = utils.latest_unpublished_season(data, ref["weather"])
st.sidebar.header("1. Season to predict")
district = st.sidebar.selectbox("District", DISTRICT_NAMES, index=DISTRICT_NAMES.index("Anuradhapura"))
season = st.sidebar.radio(
    "Season",
    ["Maha", "Yala"],
    index=["Maha", "Yala"].index(next_season),
    horizontal=True,
    help="Maha: main season, about October to March. Yala: second season, April to September.",
)
year = int(
    st.sidebar.number_input(
        "Harvest year",
        min_value=1985,
        max_value=int(data["season_year"].max()) + 1,
        value=next_year,
        step=1,
        help="The year the crop is harvested. Maha 2025/26 has harvest year 2026.",
    )
)
st.sidebar.caption(
    f"Selected: **{utils.season_label(season, year)}** in **{district}** "
    f"({DISTRICTS[district]['agro_zone']} zone, {DISTRICTS[district]['province']} Province)"
)

defaults = utils.season_defaults(ref, district, season, year)
w = defaults.weather
key = f"{district}-{season}-{year}"  # new defaults whenever the season changes
typical = utils.season_defaults(ref, district, season, 0)  # year 0 has no data -> always the typical season
solar_default = (
    w["solar_mean_mj_m2_day"] if np.isfinite(w["solar_mean_mj_m2_day"]) else typical.weather["solar_mean_mj_m2_day"]
)

st.sidebar.header("2. This season's conditions")
source_text = (
    "observed NASA POWER weather for this season"
    if defaults.weather_source == "observed"
    else "the district's typical weather (1984-2019 average)"
)
st.sidebar.caption(f"Pre-filled with {source_text} and the latest sown extent. Change any value to explore.")
sown = st.sidebar.number_input(
    "Sown extent (ha)",
    min_value=1.0,
    max_value=300000.0,
    value=float(round(defaults.sown_extent_ha)),
    step=100.0,
    key=f"sown-{key}",
)
rain = st.sidebar.slider(
    "Season rainfall (mm)", 0, 3000, int(round(min(w["rain_total_mm"], 3000))), step=10, key=f"rain-{key}"
)
temp = st.sidebar.slider("Mean temperature (°C)", 18.0, 32.0, float(round(w["t2m_mean_c"], 1)), 0.1, key=f"t-{key}")
rh = st.sidebar.slider("Relative humidity (%)", 50.0, 95.0, float(round(w["rh2m_mean_pct"], 1)), 0.5, key=f"rh-{key}")
solar = st.sidebar.slider(
    "Solar radiation (MJ/m²/day)", 12.0, 26.0, float(round(solar_default, 1)), 0.1, key=f"solar-{key}"
)
st.sidebar.header("3. What if?")
scenario = st.sidebar.select_slider(
    "Rainfall scenario",
    options=[-30, -15, 0, 15, 30],
    value=0,
    format_func=lambda v: "as entered" if v == 0 else f"{v:+d}% rain",
)


def predict_for(rain_mm: float) -> tuple[float, pd.DataFrame]:
    weather = utils.apply_weather_inputs(defaults, rain_mm, temp, rh, solar)
    row = utils.build_feature_row(ref, district, season, year, sown, weather)
    return utils.predict(model, row), row


# --------------------------------------------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------------------------------------------
st.title("🌾 PaddyCast LK")
st.caption(
    "Explainable district-level paddy yield prediction for Sri Lanka. Enter a season's conditions on the "
    "left; the model predicts the average yield and shows what drove the prediction."
)
tab_predict, tab_model, tab_about = st.tabs(["Predict", "Model info", "About the data"])

with tab_predict:
    try:
        pred, row = predict_for(rain * (1 + scenario / 100))
    except ValueError as err:
        st.error(f"Cannot make a prediction: {err}")
        st.stop()

    avg5 = utils.recent_average(data, district, season, year)
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Predicted yield",
        f"{pred:,.0f} kg/ha",
        delta=f"{pred - avg5:+,.0f} kg/ha vs recent {season} average ({avg5:,.0f})" if np.isfinite(avg5) else None,
        help=f"Recent average = mean official yield of the last 5 {season} seasons in the 10 years before "
        f"{year}, where published.",
    )
    c2.metric(
        "Estimated production",
        f"{pred * sown / 1000:,.0f} t",
        help="Rough upper estimate = predicted yield x sown extent. Official DCS production uses the net "
        "harvested area, which is usually 10-15% smaller.",
    )
    if defaults.actual_yield is not None:
        c3.metric(
            "Official DCS yield",
            f"{defaults.actual_yield:,.0f} kg/ha",
            delta=f"prediction error {pred - defaults.actual_yield:+,.0f} kg/ha",
            delta_color="off",
        )
    else:
        c3.metric("Official DCS yield", "not published yet")
    if defaults.actual_yield is not None and year <= VAL_END_YEAR:
        st.caption(
            f"Note: {utils.season_label(season, year)} was part of the data the final model was trained on "
            f"(up to {VAL_END_YEAR}), so this comparison is not a fair test. Seasons from {VAL_END_YEAR + 1} on "
            "were never seen in training."
        )
    if scenario:
        st.info(
            f"What-if scenario: rainfall {scenario:+d}% ({rain * (1 + scenario / 100):,.0f} mm instead of "
            f"{rain:,.0f} mm)."
        )
    if not 1000 <= pred <= 7000:
        st.warning("This prediction is outside the 1,000-7,000 kg/ha range seen in the data: check the inputs.")
    if row["prev_same_season_yield"].isna().iloc[0]:
        st.warning("No official yield for the same season last year: the prediction is less reliable.")

    left, right = st.columns([3, 2])
    with left:
        hist = data[(data["district"] == district) & (data["season_year"] >= 1984)]
        fig = go.Figure()
        for s in ["Maha", "Yala"]:
            h = hist[hist["season"] == s]
            fig.add_trace(
                go.Scatter(
                    x=h["season_year"],
                    y=h[TARGET],
                    mode="lines+markers",
                    name=f"{s} (official)",
                    line={"color": SEASON_COLOR[s] if s == season else GREY, "width": 2},
                    marker={"size": 5},
                    hovertemplate=f"{s} %{{x}}: %{{y:,.0f}} kg/ha<extra></extra>",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[year],
                y=[pred],
                mode="markers",
                name="This prediction",
                marker={"symbol": "diamond", "size": 14, "color": RED, "line": {"color": "white", "width": 2}},
                hovertemplate="Prediction: %{y:,.0f} kg/ha<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"{district}: official yields since 1984 and this prediction",
            yaxis_title="Yield (kg/ha)",
            xaxis_title="Harvest year",
            height=380,
            legend={"orientation": "h", "y": -0.2},
            margin={"t": 50, "b": 10},
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        scen = [-30, -15, 0, 15, 30]
        preds = [predict_for(rain * (1 + s / 100))[0] for s in scen]
        fig2 = go.Figure(
            go.Bar(
                x=[f"{s:+d}%" if s else "as entered" for s in scen],
                y=preds,
                marker_color=[BLUE if s == scenario else GREY for s in scen],
                text=[f"{p:,.0f}" for p in preds],
                textposition="outside",
                hovertemplate="%{x}: %{y:,.0f} kg/ha<extra></extra>",
            )
        )
        fig2.update_layout(
            title="What if rainfall changed?",
            yaxis_title="Predicted yield (kg/ha)",
            height=380,
            yaxis={"range": [0, max(preds) * 1.18]},
            margin={"t": 50, "b": 10},
        )
        st.plotly_chart(fig2, width="stretch")

    st.subheader("What drove this prediction?")
    try:
        exp = explanation(model, row)[0]
        contrib = pd.DataFrame({"feature": exp.feature_names, "shap": exp.values, "value": exp.data})
        contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index)
        top, rest = contrib.head(8), contrib.iloc[8:]

        def fmt(v):
            return f"{v:,.1f}" if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else str(v)

        labels = [f"{f} = {fmt(v)}" for f, v in zip(top["feature"], top["value"], strict=True)]
        labels += [f"{len(rest)} other features"]
        values = list(top["shap"]) + [float(rest["shap"].sum())]
        fig3 = go.Figure(
            go.Waterfall(
                orientation="h",
                measure=["absolute"] + ["relative"] * len(values) + ["total"],
                y=["Average prediction (base value)"] + labels + ["This prediction"],
                x=[float(exp.base_values)] + values + [0],
                text=[f"{exp.base_values:,.0f}"] + [f"{v:+,.0f}" for v in values] + [f"{pred:,.0f}"],
                increasing={"marker": {"color": RED}},
                decreasing={"marker": {"color": BLUE}},
                totals={"marker": {"color": GREY}},
                connector={"line": {"color": GREY, "width": 1}},
            )
        )
        fig3.update_layout(
            height=430,
            yaxis={"autorange": "reversed"},
            xaxis_title="kg/ha",
            margin={"t": 10, "b": 10},
            showlegend=False,
        )
        st.plotly_chart(fig3, width="stretch")
        st.caption(
            "SHAP values: red bars push the predicted yield up, blue bars push it down, starting from the "
            "model's average prediction. They add up exactly to this prediction."
        )
    except Exception as err:  # the explanation is extra information; never let it break the prediction
        st.info(f"Explanation not available for this input ({type(err).__name__}).")

with tab_model:
    chosen = metrics["chosen_model"]
    st.subheader(MODEL_NAMES.get(chosen, chosen))
    st.write(
        f"Chosen because it had the lowest RMSE on the validation years ({metrics['split']['validation']}) "
        "among the tuned models and ensembles. "
        f"It was then refitted on {metrics['split']['train'].split('-')[0]}-"
        f"{metrics['split']['validation'].split('-')[1]} and tested once on {metrics['split']['test']}."
    )
    settings = metrics["settings"].get(chosen, {}).get("final_fit", {})
    if "weights" in settings:
        st.write("Member weights:", settings["weights"])
    table = pd.DataFrame(
        {
            name: {
                "Validation RMSE": m["val"]["rmse"],
                "Test RMSE": m["test"]["rmse"],
                "Test MAE": m["test"]["mae"],
                "Test MAPE %": m["test"]["mape_pct"],
                "Test R²": m["test"]["r2"],
            }
            for name, m in metrics["models"].items()
        }
    ).T
    st.dataframe(table.sort_values("Validation RMSE"), width="stretch")
    st.caption("RMSE / MAE in kg/ha. Baselines: naive (same season last year), linear regression, decision tree.")
    for fig_name in ["model_comparison_test.png", "pred_vs_actual_test.png", "shap_bar.png"]:
        path = FIGURES_DIR / fig_name
        if path.exists():
            st.image(str(path), width="stretch")

with tab_about:
    st.markdown(
        "**Data.** Official paddy statistics by district and season (sown extent, irrigation mix, average yield) "
        "from the Department of Census and Statistics, Sri Lanka, 1979-2026, joined with monthly weather from NASA "
        "POWER at one point per district. Maha = October-March, Yala = April-September; the harvest year labels "
        "each season.\n\n"
        "**Inputs the model uses.** Past yields of the district (same season last year, the previous season, the "
        "3-season average), the sown extent and its change, the share under major and minor irrigation, the "
        "season's rainfall (total, early / mid / late, dry months, compared with the district's normal), "
        "temperature, humidity, solar radiation and wind, plus the district, season and agro-climatic zone.\n\n"
        "**Limits.** One weather point per district on a coarse grid (some neighbouring districts share weather). "
        "NASA POWER rainfall is not consistent across the decades (much lower in the 1990s than today), so the "
        "rain inputs carry less information than they seem to. Season windows are fixed, and shocks with no past "
        "example (such as the 2021-22 fertilizer crisis) cannot be predicted. The estimate supports planning; it "
        "is not an official forecast."
    )
    for name, url in LINKS.items():
        st.write(f"- {name}: {url if url else 'link will be added after upload'}")

st.divider()
st.caption(
    "Data: Department of Census and Statistics, Sri Lanka (Paddy Statistics) and the NASA Langley Research "
    "Center POWER Project. Built for CM3720 Machine Learning."
)
