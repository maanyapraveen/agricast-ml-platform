from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text

from src.config import BASE_DIR, get_database_url


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "agricast_lightgbm_return.pkl"
)

FEATURE_PATH = (
    BASE_DIR
    / "models"
    / "features.json"
)

SHAP_PATH = (
    BASE_DIR
    / "outputs"
    / "shap"
    / "feature_importance.csv"
)

PREDICTIONS_PATH = (
    BASE_DIR
    / "outputs"
    / "test_predictions.csv"
)


# ============================================================
# POSTGRESQL
# ============================================================

engine = create_engine(
    get_database_url(),
    pool_pre_ping=True,
)


# ============================================================
# HELPERS
# ============================================================

def json_float(value):
    if value is None or pd.isna(value):
        return None

    number = float(value)

    if not np.isfinite(number):
        return None

    return number


def json_records(df):
    records = df.replace({np.nan: None}).to_dict(orient="records")

    for record in records:
        for key, value in record.items():

            if isinstance(value, pd.Timestamp):
                record[key] = value.isoformat()

            elif isinstance(value, float) and not np.isfinite(value):
                record[key] = None

    return records


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r") as f:
    FEATURES = json.load(f)


# ============================================================
# API
# ============================================================

app = FastAPI(
    title="AgriCast API",
    description=(
        "AgriCast agricultural market price forecasting API "
        "with PostgreSQL, LightGBM and SHAP explainability."
    ),
    version="1.1.0",
)


# ============================================================
# REQUEST MODEL
# ============================================================

class ForecastRequest(BaseModel):

    modal_price_rs_qtl: float

    price_lag_1d: float | None = None
    price_lag_7d: float | None = None
    price_lag_30d: float | None = None

    price_7obs_mean: float | None = None
    price_30obs_mean: float | None = None

    price_pct_change_1d: float | None = None
    price_pct_change_7d: float | None = None
    price_pct_change_30d: float | None = None

    arrivals_tonnes: float | None = None
    arrivals_lag_1d: float | None = None
    arrivals_lag_7d: float | None = None
    arrivals_lag_30d: float | None = None

    rain: float | None = None
    tmax: float | None = None
    tmin: float | None = None
    temp_avg: float | None = None
    temp_avg_anomaly: float | None = None
    cum_rain_ytd: float | None = None

    year: int
    month: int
    day_of_week: int
    day_of_year: int

    month_sin: float
    month_cos: float
    doy_sin: float
    doy_cos: float

    state: str
    district: str
    market: str
    variety: str


# ============================================================
# ROOT / HEALTH
# ============================================================

@app.get("/")
def root():

    return {
        "service": "AgriCast API",
        "status": "running",
        "model": "LightGBM",
        "forecast_horizon": "7 days",
        "database": "PostgreSQL",
        "explainability": "SHAP",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "AgriCast API",
    }


# ============================================================
# DATABASE TEST
# ============================================================

@app.get("/database")
def database_status():

    try:

        with engine.connect() as conn:

            result = conn.execute(
                text("SELECT COUNT(*) FROM market_prices")
            )

            count = result.scalar()

        return {
            "database": "PostgreSQL",
            "status": "connected",
            "market_records": count,
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Database connection failed: {str(e)}",
        )


# ============================================================
# SEARCH COUNT
# ============================================================

@app.get("/search-count")
def search_count(q: str):

    q_param = f"%{q.lower().strip()}%"

    query = text("""
        SELECT COUNT(*)
        FROM market_prices
        WHERE LOWER(state) LIKE :q
           OR LOWER(district) LIKE :q
           OR LOWER(market) LIKE :q
           OR LOWER(variety) LIKE :q
    """)

    try:

        with engine.connect() as conn:

            result = conn.execute(
                query,
                {"q": q_param},
            )

            count = result.scalar()

        return {
            "query": q,
            "count": count,
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Database query failed: {str(e)}",
        )


# ============================================================
# STATES
# ============================================================

@app.get("/states")
def get_states():

    query = """
        SELECT DISTINCT state
        FROM market_prices
        WHERE state IS NOT NULL
        ORDER BY state
    """

    df = pd.read_sql(query, engine)

    return {
        "states": df["state"].tolist(),
    }


# ============================================================
# DISTRICTS
# ============================================================

@app.get("/districts/{state}")
def get_districts(state: str):

    query = text("""
        SELECT DISTINCT district
        FROM market_prices
        WHERE LOWER(TRIM(state)) = LOWER(TRIM(:state))
          AND district IS NOT NULL
        ORDER BY district
    """)

    df = pd.read_sql(
        query,
        engine,
        params={"state": state},
    )

    return {
        "state": state,
        "districts": df["district"].tolist(),
    }


# ============================================================
# MARKETS
# ============================================================

@app.get("/markets/{state}/{district}")
def get_markets(
    state: str,
    district: str,
):

    query = text("""
        SELECT DISTINCT market
        FROM market_prices
        WHERE LOWER(TRIM(state)) = LOWER(TRIM(:state))
          AND LOWER(TRIM(district)) = LOWER(TRIM(:district))
          AND market IS NOT NULL
        ORDER BY market
    """)

    df = pd.read_sql(
        query,
        engine,
        params={
            "state": state,
            "district": district,
        },
    )

    return {
        "state": state,
        "district": district,
        "markets": df["market"].tolist(),
    }


# ============================================================
# VARIETIES
# ============================================================

@app.get("/varieties/{state}/{district}/{market}")
def get_varieties(
    state: str,
    district: str,
    market: str,
):

    query = text("""
        SELECT DISTINCT variety
        FROM market_prices
        WHERE LOWER(TRIM(state)) = LOWER(TRIM(:state))
          AND LOWER(TRIM(district)) = LOWER(TRIM(:district))
          AND LOWER(TRIM(market)) = LOWER(TRIM(:market))
          AND variety IS NOT NULL
        ORDER BY variety
    """)

    df = pd.read_sql(
        query,
        engine,
        params={
            "state": state,
            "district": district,
            "market": market,
        },
    )

    return {
        "state": state,
        "district": district,
        "market": market,
        "varieties": df["variety"].tolist(),
    }


# ============================================================
# LATEST MARKET DATA
# ============================================================

@app.get("/market-data")
def market_data(
    state: str,
    district: str,
    market: str,
    variety: str,
):

    query = text("""
        SELECT
            date,
            arrivals_tonnes,
            min_price_rs_qtl,
            modal_price_rs_qtl,
            max_price_rs_qtl
        FROM market_prices
        WHERE LOWER(TRIM(state)) = LOWER(TRIM(:state))
          AND LOWER(TRIM(district)) = LOWER(TRIM(:district))
          AND LOWER(TRIM(market)) = LOWER(TRIM(:market))
          AND LOWER(TRIM(variety)) = LOWER(TRIM(:variety))
        ORDER BY date DESC
        LIMIT 1
    """)

    df = pd.read_sql(
        query,
        engine,
        params={
            "state": state,
            "district": district,
            "market": market,
            "variety": variety,
        },
    )

    if df.empty:

        raise HTTPException(
            status_code=404,
            detail="Market/variety combination not found.",
        )

    row = df.iloc[0]

    return {
        "date": str(row["date"]),
        "arrivals_tonnes": json_float(row["arrivals_tonnes"]),
        "min_price": json_float(row["min_price_rs_qtl"]),
        "modal_price": json_float(row["modal_price_rs_qtl"]),
        "max_price": json_float(row["max_price_rs_qtl"]),
    }


# ============================================================
# RECENT HISTORY
# ============================================================

@app.get("/history")
def history(
    state: str,
    district: str,
    market: str,
    variety: str,
    days: int = 30,
):

    days = max(1, min(days, 365))

    query = text("""
        SELECT
            date,
            modal_price_rs_qtl,
            arrivals_tonnes
        FROM market_prices
        WHERE LOWER(TRIM(state)) = LOWER(TRIM(:state))
          AND LOWER(TRIM(district)) = LOWER(TRIM(:district))
          AND LOWER(TRIM(market)) = LOWER(TRIM(:market))
          AND LOWER(TRIM(variety)) = LOWER(TRIM(:variety))
        ORDER BY date DESC
        LIMIT :days
    """)

    df = pd.read_sql(
        query,
        engine,
        params={
            "state": state,
            "district": district,
            "market": market,
            "variety": variety,
            "days": days,
        },
    )

    if df.empty:

        raise HTTPException(
            status_code=404,
            detail="No historical data found.",
        )

    df = df.sort_values("date")

    return {
        "data": json_records(df),
    }


# ============================================================
# FORECAST
# ============================================================

@app.post("/forecast")
def forecast(request: ForecastRequest):

    data = request.model_dump()

    current_price = float(
        data["modal_price_rs_qtl"]
    )

    if current_price <= 0:

        raise HTTPException(
            status_code=400,
            detail="Current price must be greater than zero.",
        )

    # --------------------------------------------------------
    # Fill missing numeric values
    # --------------------------------------------------------

    categorical = [
        "state",
        "district",
        "market",
        "variety",
    ]

    numeric_features = [
        col
        for col in FEATURES
        if col not in categorical
    ]

    for col in numeric_features:

        if data.get(col) is None:
            data[col] = 0.0

    # --------------------------------------------------------
    # Create dataframe
    # --------------------------------------------------------

    X = pd.DataFrame([data])

    X = X.reindex(
        columns=FEATURES
    )

    # --------------------------------------------------------
    # Categorical columns
    # --------------------------------------------------------

    for col in categorical:

        if col in X.columns:

            X[col] = X[col].astype("category")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    predicted_return = float(
        model.predict(X)[0]
    )

    predicted_price = (
        current_price
        *
        np.exp(predicted_return)
    )

    change_pct = (
        (predicted_price / current_price) - 1
    ) * 100

    if change_pct > 0:
        direction = "increase"

    elif change_pct < 0:
        direction = "decrease"

    else:
        direction = "stable"

    return {
        "state": data["state"],
        "district": data["district"],
        "market": data["market"],
        "variety": data["variety"],
        "current_price": round(
            current_price,
            2,
        ),
        "predicted_price_7d": round(
            float(predicted_price)
            if np.isfinite(predicted_price)
            else 0.0,
            2,
        ),
        "predicted_change_pct": round(
            float(change_pct)
            if np.isfinite(change_pct)
            else 0.0,
            2,
        ),
        "direction": direction,
    }


# ============================================================
# SAVED PREDICTIONS
# ============================================================

@app.get("/predictions")
def predictions(limit: int = 50):

    if not PREDICTIONS_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="Prediction file not found.",
        )

    limit = max(1, min(limit, 1000))

    df = pd.read_csv(
        PREDICTIONS_PATH
    )

    df = df.tail(limit)

    return {
        "count": len(df),
        "data": json_records(df),
    }


# ============================================================
# SHAP FEATURE IMPORTANCE
# ============================================================

@app.get("/shap")
def shap_importance(limit: int = 15):

    if not SHAP_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="SHAP feature importance file not found.",
        )

    limit = max(1, min(limit, 50))

    df = pd.read_csv(
        SHAP_PATH
    )

    # Automatically detect the importance column
    possible_importance_columns = [
        "importance",
        "mean_abs_shap",
        "mean_abs_shap_value",
        "mean_abs_shap_values",
        "shap_importance",
    ]

    importance_column = None

    for column in possible_importance_columns:

        if column in df.columns:

            importance_column = column
            break

    if importance_column is not None:

        df = df.sort_values(
            importance_column,
            ascending=False,
        )

    df = df.head(limit)

    return {
        "count": len(df),
        "features": json_records(df),
    }


# ============================================================
# SHAP TOP FEATURE
# ============================================================

@app.get("/shap/top")
def shap_top_feature():

    if not SHAP_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="SHAP feature importance file not found.",
        )

    df = pd.read_csv(
        SHAP_PATH
    )

    possible_importance_columns = [
        "importance",
        "mean_abs_shap",
        "mean_abs_shap_value",
        "mean_abs_shap_values",
        "shap_importance",
    ]

    importance_column = None

    for column in possible_importance_columns:

        if column in df.columns:

            importance_column = column
            break

    if importance_column is None:

        return {
            "feature": df.iloc[0].to_dict()
        }

    row = df.sort_values(
        importance_column,
        ascending=False,
    ).iloc[0]

    return {
        "feature": row.iloc[0],
        "importance": json_float(
            row[importance_column]
        ),
    }