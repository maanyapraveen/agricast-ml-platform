# ============================================================
# AGRICAST - STREAMLIT FRONTEND
# ============================================================

from pathlib import Path
from textwrap import dedent
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="AgriCast",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

FEATURE_PATH = BASE_DIR / "data" / "processed" / "agricast_features.csv"

API_URL = "http://127.0.0.1:8001"


# ============================================================
# HTML HELPER
# IMPORTANT:
# dedent() prevents Streamlit from interpreting indented HTML
# as a Markdown code block.
# ============================================================

def render_html(content):
    cleaned = "\n".join(line.strip() for line in content.splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


# ============================================================
# CUSTOM CSS
# ============================================================

render_html(
    """
    <style>
    .stApp {
        background: #f6f3eb;
        color: #263c2d;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    /* ---------- BRAND ---------- */

    .brand {
        display: flex;
        align-items: center;
        gap: 20px;
        margin-bottom: 5px;
    }

    .brand-icon {
        width: 72px;
        height: 72px;
        border-radius: 22px;
        background: #315c3b;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 38px;
    }

    .brand-name {
        font-family: Georgia, serif;
        font-size: 54px;
        font-weight: 700;
        color: #294632;
        line-height: 1;
    }

    .tagline {
        margin-left: 92px;
        margin-top: 8px;
        margin-bottom: 35px;
        color: #6d796e;
        font-size: 19px;
    }

    /* ---------- SEARCH ---------- */

    .search-label {
        color: #3e5846;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-top: 15px;
        margin-bottom: 8px;
    }

    /* ---------- SECTION ---------- */

    .section-title {
        color: #36543e;
        font-size: 18px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-top: 25px;
        margin-bottom: 5px;
    }

    .section-description {
        color: #59665d;
        font-size: 17px;
        margin-bottom: 20px;
    }

    /* ---------- MARKET HEADER ---------- */

    .market-header {
        background: #315c3b;
        color: white;
        border-radius: 25px;
        padding: 25px 32px;
        margin-top: 30px;
        margin-bottom: 20px;
    }

    .market-title {
        font-family: Georgia, serif;
        font-size: 27px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .market-subtitle {
        color: #dfe9df;
        font-size: 15px;
    }

    /* ---------- METRIC CARDS ---------- */

    .metric-card {
        background: #fffdf8;
        border: 1px solid #ddd8c9;
        border-radius: 20px;
        padding: 25px;
        min-height: 145px;
    }

    .metric-label {
        color: #727c72;
        font-size: 15px;
        margin-bottom: 18px;
    }

    .metric-value {
        color: #294632;
        font-size: 30px;
        font-weight: 700;
    }

    .metric-sub {
        color: #858d84;
        font-size: 14px;
        margin-top: 7px;
    }

    /* ---------- FORECAST ---------- */

    .forecast-card {
        background: #eef3e5;
        border: 1px solid #d8dfc9;
        border-radius: 24px;
        padding: 30px;
        min-height: 320px;
    }

    .forecast-title {
        font-family: Georgia, serif;
        font-size: 25px;
        font-weight: 700;
        color: #294632;
        margin-bottom: 30px;
    }

    .forecast-label {
        color: #707b71;
        font-size: 16px;
        margin-bottom: 8px;
    }

    .forecast-price {
        color: #315c3b;
        font-size: 43px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .forecast-change-up {
        color: #43814d;
        font-size: 23px;
        font-weight: 700;
    }

    .forecast-change-down {
        color: #a65345;
        font-size: 23px;
        font-weight: 700;
    }

    .forecast-note {
        color: #6d786f;
        font-size: 14px;
        margin-top: 25px;
        line-height: 1.5;
    }

    /* ---------- INFO ---------- */

    .info-box {
        background: #eef1e6;
        border-left: 5px solid #52785a;
        border-radius: 12px;
        padding: 18px 22px;
        color: #59645b;
        margin-top: 30px;
        font-size: 14px;
    }

    /* ---------- FOOTER ---------- */

    .footer {
        border-top: 1px solid #d8d3c5;
        margin-top: 40px;
        padding-top: 20px;
        color: #718074;
        font-size: 14px;
    }

    /* ---------- STREAMLIT INPUTS ---------- */

    div[data-baseweb="select"] > div {
        background-color: #fffdf8 !important;
        border-color: #d7d1c2 !important;
        color: #263c2d !important;
    }

    div[data-baseweb="select"] span {
        color: #263c2d !important;
    }

    input {
        color: #263c2d !important;
    }

    /* ---------- BUTTON ---------- */

    .stButton > button {
        background: #315c3b !important;
        color: white !important;
        border: none !important;
        border-radius: 13px !important;
        height: 52px !important;
        font-size: 17px !important;
        font-weight: 600 !important;
    }

    .stButton > button:hover {
        background: #274c31 !important;
        color: white !important;
    }

    /* ---------- SEARCH BOX ---------- */

    div[data-testid="stTextInput"] input {
        background: #fffdf8 !important;
        border: 1px solid #d7d1c2 !important;
        border-radius: 13px !important;
        font-size: 16px !important;
        padding: 12px 15px !important;
    }

    </style>
    """
)


# ============================================================
# API HELPER Function
# ============================================================

def api_get(endpoint, params=None):
    try:
        response = requests.get(f"{API_URL}{endpoint}", params=params, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error ({endpoint}): Returned status code {response.status_code}")
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to AgriCast backend API: {e}")
    return None


# ============================================================
# LOAD FEATURES (FOR FORECAST INGESTION ONLY)
# ============================================================

@st.cache_data
def load_features():
    if not FEATURE_PATH.exists():
        return None

    try:
        features = pd.read_csv(FEATURE_PATH)

        if "date" in features.columns:
            features["date"] = pd.to_datetime(
                features["date"],
                errors="coerce",
            )

        return features

    except Exception:
        return None


features_df = load_features()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_float(value, default=0.0):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception:
        pass
    return default


def safe_optional_float(value):
    result = safe_float(value, np.nan)
    return result if np.isfinite(result) else np.nan


# ============================================================
# COLUMN CONSTANTS
# ============================================================

STATE_COL = "state"
DISTRICT_COL = "district"
MARKET_COL = "market"
VARIETY_COL = "variety"
PRICE_COL = "modal_price_rs_qtl"
ARRIVALS_COL = "arrivals_tonnes"
MIN_PRICE_COL = "min_price_rs_qtl"
MAX_PRICE_COL = "max_price_rs_qtl"


# ============================================================
# HEADER
# ============================================================

render_html(
    """
    <div class="brand">
        <div class="brand-icon">🌾</div>
        <div class="brand-name">AgriCast</div>
    </div>

    <div class="tagline">
        India's mandi prices, made easier to understand.
    </div>
    """
)


# ============================================================
# API STATUS
# ============================================================

api_connected = False
api_info = {}

try:
    response = requests.get(
        f"{API_URL}/",
        timeout=2,
    )

    if response.status_code == 200:
        api_connected = True
        try:
            api_info = response.json()
        except Exception:
            api_info = {}

except requests.exceptions.RequestException:
    api_connected = False


# Small API status indicator
if api_connected:
    st.success("API connected")
else:
    st.warning(
        "API is not connected. Historical market data is still available, "
        "but forecasting requires FastAPI to be running."
    )


# ============================================================
# SEARCH
# ============================================================

search = st.text_input(
    "Search crop or mandi",
    placeholder="🔎  Search crop or mandi... (e.g. Onion, Bengaluru, Azadpur)",
    label_visibility="collapsed",
)

if search:
    search_res = api_get("/search-count", params={"q": search})
    if search_res:
        count = search_res.get("count", 0)
        if count > 0:
            st.info(
                f"{count:,} matching records found in database. "
                "Use the filters below to select a market."
            )
        else:
            st.warning("No matching market or crop found.")


# ============================================================
# MARKET SELECTION
# ============================================================

render_html(
    """
    <div class="section-title">🌱 FIND YOUR MARKET</div>

    <div class="section-description">
        Choose a crop and mandi to see its latest reported price and
        7-day outlook.
    </div>
    """
)


# ------------------------------------------------------------
# STATE
# ------------------------------------------------------------

states_res = api_get("/states")
states = sorted(states_res.get("states", [])) if states_res else []

if not states:
    st.error("No states are available from the API backend.")
    st.stop()

selected_state = st.selectbox(
    "State",
    states,
)


# ------------------------------------------------------------
# DISTRICT
# ------------------------------------------------------------

districts_res = api_get(f"/districts/{selected_state}")
districts = sorted(districts_res.get("districts", [])) if districts_res else []

if not districts:
    st.error("No districts found for the selected state.")
    st.stop()

selected_district = st.selectbox(
    "District",
    districts,
)


# ------------------------------------------------------------
# MARKET
# ------------------------------------------------------------

markets_res = api_get(f"/markets/{selected_state}/{selected_district}")
markets = sorted(markets_res.get("markets", [])) if markets_res else []

if not markets:
    st.error("No mandis found for the selected district.")
    st.stop()

selected_market = st.selectbox(
    "Mandi",
    markets,
)


# ------------------------------------------------------------
# VARIETY
# ------------------------------------------------------------

varieties_res = api_get(f"/varieties/{selected_state}/{selected_district}/{selected_market}")
varieties = sorted(varieties_res.get("varieties", [])) if varieties_res else []

if not varieties:
    st.error("No crop varieties found for the selected mandi.")
    st.stop()

selected_variety = st.selectbox(
    "Crop / Variety",
    varieties,
)


# ============================================================
# SELECTED MARKET DATA
# ============================================================

market_data_res = api_get("/market-data", params={
    "state": selected_state,
    "district": selected_district,
    "market": selected_market,
    "variety": selected_variety
})

if not market_data_res:
    st.warning("No data available for this market selection from the database.")
    st.stop()

latest_date_str = market_data_res.get("date")
if not latest_date_str:
    st.warning("No date information returned for this market selection.")
    st.stop()

latest_date = pd.to_datetime(latest_date_str)

price = safe_float(market_data_res.get("modal_price"), np.nan)
minimum = safe_optional_float(market_data_res.get("min_price"))
maximum = safe_optional_float(market_data_res.get("max_price"))
arrivals = safe_optional_float(market_data_res.get("arrivals_tonnes"))

history_res = api_get(
    "/history",
    params={
        "state": selected_state,
        "district": selected_district,
        "market": selected_market,
        "variety": selected_variety,
        "days": 30,
    },
)

chart_data = pd.DataFrame()
avg_30 = np.nan

if history_res and history_res.get("data"):
    chart_data = pd.DataFrame(history_res["data"])

    if "date" in chart_data.columns:
        chart_data["date"] = pd.to_datetime(
            chart_data["date"],
            errors="coerce",
        )

    if PRICE_COL in chart_data.columns:
        avg_30 = chart_data[PRICE_COL].mean()

latest = pd.Series(
    {
        "date": latest_date,
        STATE_COL: selected_state,
        DISTRICT_COL: selected_district,
        MARKET_COL: selected_market,
        VARIETY_COL: selected_variety,
        PRICE_COL: price,
        MIN_PRICE_COL: minimum,
        MAX_PRICE_COL: maximum,
        ARRIVALS_COL: arrivals,
    }
)


# ============================================================
# MARKET HEADER
# ============================================================

render_html(
    f"""
    <div class="market-header">

        <div class="market-title">
            📍 {selected_market} · {selected_district}, {selected_state}
        </div>

        <div class="market-subtitle">
            {selected_variety}
            &nbsp; • &nbsp;
            Latest reported:
            {latest_date.strftime("%d %b %Y")}
        </div>

    </div>
    """
)


# ============================================================
# METRICS
# ============================================================

c1, c2, c3, c4 = st.columns(4)

with c1:
    price_text = (
        f"₹{price:,.0f}"
        if np.isfinite(price)
        else "—"
    )

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Modal Price</div>
            <div class="metric-value">{price_text}</div>
            <div class="metric-sub">per quintal</div>
        </div>
        """
    )

with c2:
    minimum_text = (
        f"₹{minimum:,.0f}"
        if pd.notna(minimum)
        else "—"
    )

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Minimum Price</div>
            <div class="metric-value">{minimum_text}</div>
            <div class="metric-sub">per quintal</div>
        </div>
        """
    )

with c3:
    maximum_text = (
        f"₹{maximum:,.0f}"
        if pd.notna(maximum)
        else "—"
    )

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">Maximum Price</div>
            <div class="metric-value">{maximum_text}</div>
            <div class="metric-sub">per quintal</div>
        </div>
        """
    )

with c4:
    avg_text = (
        f"₹{avg_30:,.0f}"
        if pd.notna(avg_30)
        else "—"
    )

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">30-Day Avg Price</div>
            <div class="metric-value">{avg_text}</div>
            <div class="metric-sub">per quintal</div>
        </div>
        """
    )


# ============================================================
# PRICE TREND
# ============================================================

fig = go.Figure()

if not chart_data.empty and PRICE_COL in chart_data.columns:
    fig.add_trace(
        go.Scatter(
            x=chart_data["date"],
            y=chart_data[PRICE_COL],
            mode="lines",
            line=dict(
                color="#315c3b",
                width=2,
            ),
            fill="tozeroy",
            fillcolor="rgba(49,92,59,0.08)",
        )
    )

fig.update_layout(
    title="Price Trend",
    height=420,
    margin=dict(
        l=20,
        r=20,
        t=50,
        b=20,
    ),
    paper_bgcolor="#fffdf8",
    plot_bgcolor="#fffdf8",
    font=dict(
        color="#647064",
    ),
    xaxis=dict(
        title="",
    ),
    yaxis=dict(
        title="₹ / quintal",
    ),
    showlegend=False,
)


# ============================================================
# FORECAST SECTION
# ============================================================

chart_col, forecast_col = st.columns(
    [1.7, 1],
)

with chart_col:
    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displayModeBar": False,
        },
    )

with forecast_col:
    render_html(
        """
        <div class="forecast-card">
            <div class="forecast-title">
                📈 7-Day Outlook
            </div>

            <div class="forecast-label">
                Forecast horizon
            </div>

            <div style="
                font-size:18px;
                color:#294632;
                margin-top:5px;
            ">
                Next 7 days
            </div>

            <div class="forecast-note">
                Based on recent prices, market arrivals,
                weather and seasonal patterns.
            </div>
        </div>
        """
    )

    generate = st.button(
        "Generate 7-Day Forecast",
        width="stretch",
    )


# ============================================================
# FORECAST
# ============================================================

if generate:

    if not api_connected:
        st.error(
            "Forecast API is not connected. "
            "Start FastAPI first with your API command."
        )

    elif not np.isfinite(price) or price <= 0:
        st.error(
            "The selected market has an invalid current price. "
            "Please choose another market/variety."
        )

    else:
        with st.spinner("Preparing the 7-day forecast..."):

            try:
                # ------------------------------------------------
                # Find the latest feature row for this market
                # ------------------------------------------------

                feature_row = latest.copy()

                if features_df is not None and not features_df.empty:

                    required_feature_columns = [
                        "state",
                        "district",
                        "market",
                        "variety",
                    ]

                    if all(
                        col in features_df.columns
                        for col in required_feature_columns
                    ):

                        feature_matches = features_df[
                            (features_df["state"].astype(str) == selected_state)
                            & (
                                features_df["district"].astype(str)
                                == selected_district
                            )
                            & (
                                features_df["market"].astype(str)
                                == selected_market
                            )
                            & (
                                features_df["variety"].astype(str)
                                == selected_variety
                            )
                        ].copy()

                        if not feature_matches.empty:

                            if "date" in feature_matches.columns:
                                feature_matches = (
                                    feature_matches
                                    .sort_values("date")
                                )

                            feature_row = (
                                feature_matches.iloc[-1].copy()
                            )

                # ------------------------------------------------
                # Build API request
                # ------------------------------------------------

                feature_names = [
                    "modal_price_rs_qtl",
                    "price_lag_1d",
                    "price_lag_7d",
                    "price_lag_30d",
                    "price_7obs_mean",
                    "price_30obs_mean",
                    "price_pct_change_1d",
                    "price_pct_change_7d",
                    "price_pct_change_30d",
                    "arrivals_tonnes",
                    "arrivals_lag_1d",
                    "arrivals_lag_7d",
                    "arrivals_lag_30d",
                    "rain",
                    "tmax",
                    "tmin",
                    "temp_avg",
                    "temp_avg_anomaly",
                    "cum_rain_ytd",
                    "year",
                    "month",
                    "day_of_week",
                    "day_of_year",
                    "month_sin",
                    "month_cos",
                    "doy_sin",
                    "doy_cos",
                ]

                request_data = {}

                for feature in feature_names:

                    if feature in feature_row.index:

                        value = feature_row[feature]

                        # Dates / categorical values should not enter
                        # this numeric feature list.
                        request_data[feature] = safe_float(
                            value,
                            0.0,
                        )

                    else:
                        request_data[feature] = 0.0

                # ------------------------------------------------
                # IMPORTANT:
                # Always use values selected by the user.
                # ------------------------------------------------

                request_data["state"] = selected_state
                request_data["district"] = selected_district
                request_data["market"] = selected_market
                request_data["variety"] = selected_variety

                request_data["modal_price_rs_qtl"] = price

                # Ensure date-derived features are populated if they
                # were missing from the feature CSV.
                request_data["year"] = int(
                    safe_float(
                        feature_row.get(
                            "year",
                            latest_date.year,
                        ),
                        latest_date.year,
                    )
                )

                request_data["month"] = int(
                    safe_float(
                        feature_row.get(
                            "month",
                            latest_date.month,
                        ),
                        latest_date.month,
                    )
                )

                request_data["day_of_week"] = int(
                    safe_float(
                        feature_row.get(
                            "day_of_week",
                            latest_date.dayofweek,
                        ),
                        latest_date.dayofweek,
                    )
                )

                request_data["day_of_year"] = int(
                    safe_float(
                        feature_row.get(
                            "day_of_year",
                            latest_date.dayofyear,
                        ),
                        latest_date.dayofyear,
                    )
                )

                # ------------------------------------------------
                # API REQUEST
                # ------------------------------------------------

                result = requests.post(
                    f"{API_URL}/forecast",
                    json=request_data,
                    timeout=60,
                )

                if result.status_code != 200:

                    st.error(
                        f"Forecast API returned HTTP "
                        f"{result.status_code}."
                    )

                    st.code(
                        result.text,
                        language="json",
                    )

                else:

                    forecast = result.json()

                    # Guard against NaN / Infinity returned by API.
                    predicted_price = safe_float(
                        forecast.get(
                            "predicted_price_7d",
                            np.nan,
                        ),
                        np.nan,
                    )

                    change = safe_float(
                        forecast.get(
                            "predicted_change_pct",
                            np.nan,
                        ),
                        np.nan,
                    )

                    direction = forecast.get(
                        "direction",
                        "stable",
                    )

                    if not np.isfinite(predicted_price):
                        st.error(
                            "Forecast returned an invalid price "
                            "(NaN or Infinity)."
                        )

                    elif not np.isfinite(change):
                        st.error(
                            "Forecast returned an invalid percentage "
                            "(NaN or Infinity)."
                        )

                    else:

                        if change >= 0:
                            change_text = f"↑ {change:.2f}%"
                            change_class = "forecast-change-up"
                        else:
                            change_text = f"↓ {abs(change):.2f}%"
                            change_class = "forecast-change-down"

                        render_html(
                            f"""
                            <div class="forecast-card">

                                <div class="forecast-title">
                                    📈 7-Day Outlook
                                </div>

                                <div class="forecast-label">
                                    Predicted price · 7 days later
                                </div>

                                <div class="forecast-price">
                                    ₹{predicted_price:,.0f}
                                </div>

                                <div class="{change_class}">
                                    {change_text}
                                </div>

                                <div class="forecast-note">
                                    Expected direction:
                                    <b>{str(direction).title()}</b>
                                    <br><br>
                                    Based on recent prices,
                                    market arrivals, weather
                                    and seasonal patterns.
                                </div>

                            </div>
                            """
                        )

            except requests.exceptions.Timeout:
                st.error(
                    "The forecast API took too long to respond. "
                    "Check that FastAPI and the LightGBM model are running."
                )

            except requests.exceptions.RequestException as e:
                st.error(
                    f"Could not connect to the AgriCast API: {e}"
                )

            except ValueError as e:
                st.error(
                    f"The API returned invalid JSON: {e}"
                )

            except Exception as e:
                st.error(
                    f"Forecast failed: {e}"
                )


# ============================================================
# INFORMATION NOTE
# ============================================================

render_html(
    """
    <div class="info-box">
        <b>Note:</b>
        Prices are based on reported mandi data and may not
        reflect real-time market conditions. Forecasts are
        estimates and should not be treated as guaranteed
        future prices.
    </div>
    """
)


# ============================================================
# FOOTER
# ============================================================

render_html(
    """
    <div class="footer">
        🌾 <b>AgriCast</b>
        <br>
        Agricultural market intelligence
        <br><br>
        Built using historical mandi prices,
        market arrivals, weather and seasonal patterns.
    </div>
    """
)
