from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "original_dataset.csv"
)

PROCESSED_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "agricast_clean.csv"
)


# ============================================================
# WORKFLOW
# ============================================================

def main():
    print("=" * 70)
    print("AGRICAST DATA CLEANING")
    print("=" * 70)

    df = pd.read_csv(RAW_PATH)

    print(f"Initial rows: {len(df):,}")
    print(f"Initial columns: {len(df.columns)}")

    # ============================================================
    # BASIC CLEANING
    # ============================================================

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "modal_price_rs_qtl"]
    ).copy()

    # Remove zero / negative target prices
    df = df[
        df["modal_price_rs_qtl"] > 0
    ].copy()

    # ============================================================
    # PRICE CONSISTENCY
    # ============================================================

    inconsistent = (
        (df["min_price_rs_qtl"] > df["modal_price_rs_qtl"])
        |
        (df["modal_price_rs_qtl"] > df["max_price_rs_qtl"])
        |
        (df["min_price_rs_qtl"] > df["max_price_rs_qtl"])
    )

    print(
        "Inconsistent price rows:",
        inconsistent.sum()
    )

    df = df[~inconsistent].copy()

    # ============================================================
    # REMOVE UNNECESSARY COLUMNS
    # ============================================================

    df = df.drop(
        columns=[
            "group",
            "arrival_zero",
            "festival_name"
        ],
        errors="ignore"
    )

    # ============================================================
    # REMOVE EXACT DUPLICATES
    # ============================================================

    before = len(df)

    df = df.drop_duplicates().copy()

    print(
        "Duplicate rows removed:",
        before - len(df)
    )

    # ============================================================
    # HANDLE MISSING WEATHER VALUES
    # ============================================================

    weather_columns = [
        "rain",
        "tmax",
        "tmin",
        "temp_avg",
        "avg_temp_avg_5m",
        "avg_tmax_5m",
        "avg_tmin_5m",
        "avg_rain_5m",
        "cum_rain_5m",
        "temp_avg_expanding_mean",
        "temp_avg_district_mean",
        "temp_avg_anomaly",
        "cum_rain_ytd"
    ]

    weather_columns = [
        col
        for col in weather_columns
        if col in df.columns
    ]

    # Fill within market using temporal information
    df = df.sort_values(
        ["market_key", "date"]
    )

    df[weather_columns] = (
        df.groupby("market_key")[weather_columns]
        .transform(
            lambda x: x.ffill().bfill()
        )
    )

    # ============================================================
    # REMAINING NUMERIC MISSING VALUES
    # ============================================================

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numeric_columns:

        if df[column].isna().any():

            df[column] = df[column].fillna(
                df[column].median()
            )

    # ============================================================
    # REMAINING CATEGORICAL MISSING VALUES
    # ============================================================

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:

        if df[column].isna().any():

            df[column] = df[column].fillna(
                "Unknown"
            )

    # ============================================================
    # FINAL CHECK
    # ============================================================

    print("\n" + "=" * 70)
    print("CLEANING RESULTS")
    print("=" * 70)

    print("Rows:", f"{len(df):,}")
    print("Columns:", len(df.columns))

    print(
        "Date:",
        df["date"].min(),
        "→",
        df["date"].max()
    )

    print(
        "Markets:",
        df["market_key"].nunique()
    )

    print(
        "States:",
        df["state"].nunique()
    )

    print(
        "Missing values:",
        df.isna().sum().sum()
    )

    print(
        "Target minimum:",
        df["modal_price_rs_qtl"].min()
    )

    print(
        "Target maximum:",
        df["modal_price_rs_qtl"].max()
    )

    # ============================================================
    # SAVE
    # ============================================================

    PROCESSED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_PATH,
        index=False
    )

    print("\nSaved to:")
    print(PROCESSED_PATH)

    print("\nDATA CLEANING COMPLETE")


if __name__ == "__main__":
    main()
