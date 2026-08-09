from pathlib import Path
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "agricast_features.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = (
    MODEL_DIR
    / "agricast_lightgbm_return.pkl"
)

FEATURE_PATH = (
    MODEL_DIR
    / "features.json"
)

PREDICTIONS_PATH = (
    BASE_DIR
    / "outputs"
    / "test_predictions.csv"
)


# ============================================================
# WORKFLOW
# ============================================================

def main():
    print("=" * 70)
    print("AGRICAST MODEL TRAINING")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    # ============================================================
    # FEATURES
    # ============================================================

    features = [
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

        "state",
        "district",
        "market",
        "variety"
    ]

    features = [
        f for f in features
        if f in df.columns
    ]

    # ============================================================
    # CATEGORICAL FEATURES
    # ============================================================

    categorical_features = [
        "state",
        "district",
        "market",
        "variety"
    ]

    categorical_features = [
        c for c in categorical_features
        if c in features
    ]

    for col in categorical_features:
        df[col] = df[col].astype("category")

    # ============================================================
    # TIME SPLIT
    # ============================================================

    train = df[
        df["date"] < "2023-01-01"
    ].copy()

    validation = df[
        (df["date"] >= "2023-01-01")
        &
        (df["date"] < "2024-01-01")
    ].copy()

    test = df[
        df["date"] >= "2024-01-01"
    ].copy()

    X_train = train[features]
    X_val = validation[features]
    X_test = test[features]

    y_train = train["target_return"]
    y_val = validation["target_return"]
    y_test = test["target_return"]

    print("\nTrain:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))
    print("Features:", len(features))

    # ============================================================
    # LIGHTGBM
    # ============================================================

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.2,
        reg_lambda=2.0,
        random_state=42,
        verbosity=-1
    )

    model.fit(
        X_train,
        y_train,
        categorical_feature=categorical_features,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(
                50,
                verbose=False
            )
        ]
    )

    # ============================================================
    # RETURN EVALUATION
    # ============================================================

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    print("\n" + "=" * 70)
    print("RETURN MODEL")
    print("=" * 70)

    print(
        "Validation MAE:",
        round(
            mean_absolute_error(
                y_val,
                val_pred
            ),
            4
        )
    )

    print(
        "Validation RMSE:",
        round(
            np.sqrt(
                mean_squared_error(
                    y_val,
                    val_pred
                )
            ),
            4
        )
    )

    print(
        "Validation R2:",
        round(
            r2_score(
                y_val,
                val_pred
            ),
            4
        )
    )

    print(
        "Test MAE:",
        round(
            mean_absolute_error(
                y_test,
                test_pred
            ),
            4
        )
    )

    print(
        "Test RMSE:",
        round(
            np.sqrt(
                mean_squared_error(
                    y_test,
                    test_pred
                )
            ),
            4
        )
    )

    print(
        "Test R2:",
        round(
            r2_score(
                y_test,
                test_pred
            ),
            4
        )
    )

    # ============================================================
    # CONVERT RETURN TO PRICE
    # ============================================================

    predicted_price = (
        test["modal_price_rs_qtl"].values
        *
        np.exp(test_pred)
    )

    actual_price = test["target_price"].values

    mae = mean_absolute_error(
        actual_price,
        predicted_price
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_price,
            predicted_price
        )
    )

    mape = np.mean(
        np.abs(
            (actual_price - predicted_price)
            / actual_price
        )
    ) * 100

    print("\n" + "=" * 70)
    print("7-DAY PRICE FORECAST")
    print("=" * 70)

    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("MAPE:", round(mape, 2), "%")

    # ============================================================
    # SAVE MODEL
    # ============================================================

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    with open(FEATURE_PATH, "w") as f:
        json.dump(features, f, indent=2)

    # ============================================================
    # SAVE PREDICTIONS
    # ============================================================

    predictions = test[
        [
            "date",
            "target_date",
            "state",
            "district",
            "market",
            "variety",
            "modal_price_rs_qtl",
            "target_price"
        ]
    ].copy()

    predictions["predicted_price"] = predicted_price

    predictions["predicted_change_pct"] = (
        (
            predictions["predicted_price"]
            /
            predictions["modal_price_rs_qtl"]
        ) - 1
    ) * 100

    PREDICTIONS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("\nModel saved:")
    print(MODEL_PATH)

    print("\nFeatures saved:")
    print(FEATURE_PATH)

    print("\nPredictions saved:")
    print(PREDICTIONS_PATH)

    print("\nTRAINING COMPLETE")


if __name__ == "__main__":
    main()
