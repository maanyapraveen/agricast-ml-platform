from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "agricast_lightgbm_return.pkl"
FEATURE_PATH = BASE_DIR / "models" / "features.json"


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r") as f:
    features = json.load(f)


# ============================================================
# PREDICTION
# ============================================================

def predict_price(row):
    """
    Predict agricultural market price 7 days ahead.

    row must contain:
        modal_price_rs_qtl
        and all model features.
    """

    data = pd.DataFrame([row])

    # Preserve categorical columns
    for col in ["state", "district", "market", "variety"]:
        if col in data.columns:
            data[col] = data[col].astype("category")

    X = data[features]

    predicted_return = model.predict(X)[0]

    current_price = float(
        row["modal_price_rs_qtl"]
    )

    predicted_price = (
        current_price *
        np.exp(predicted_return)
    )

    change_pct = (
        (predicted_price / current_price) - 1
    ) * 100

    return {
        "current_price": round(
            current_price, 2
        ),
        "predicted_price_7d": round(
            predicted_price, 2
        ),
        "predicted_change_pct": round(
            change_pct, 2
        )
    }