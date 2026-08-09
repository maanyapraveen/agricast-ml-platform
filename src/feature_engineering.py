from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "agricast_clean.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "agricast_features.csv"
)

GROUP_COLS = ["market_key", "variety"]
TARGET = "modal_price_rs_qtl"


# ============================================================
# HELPERS
# ============================================================

def add_calendar_lag(
    data,
    column,
    days,
    name
):

    lookup = data[
        GROUP_COLS +
        ["date", column]
    ].copy()

    lookup["date"] = (
        lookup["date"] +
        pd.Timedelta(days=days)
    )

    lookup = lookup.rename(
        columns={column: name}
    )

    return data.merge(
        lookup[
            GROUP_COLS +
            ["date", name]
        ],
        on=GROUP_COLS + ["date"],
        how="left",
        validate="one_to_one"
    )


# ============================================================
# WORKFLOW
# ============================================================

def main():
    print("=" * 70)
    print("AGRICAST FEATURE ENGINEERING")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        GROUP_COLS + ["date"]
    ).reset_index(drop=True)

    # ============================================================
    # REMOVE MARKET + VARIETY + DATE DUPLICATES
    # ============================================================

    df = (
        df.groupby(
            GROUP_COLS + ["date"],
            as_index=False
        )
        .agg({
            TARGET: "mean",
            "arrivals_tonnes": "sum"
        })
        .merge(
            df.drop(
                columns=[
                    TARGET,
                    "arrivals_tonnes"
                ]
            ),
            on=GROUP_COLS + ["date"],
            how="left"
        )
    )

    df = df.drop_duplicates(
        subset=GROUP_COLS + ["date"]
    ).copy()

    # ============================================================
    # T+7 TARGET
    # ============================================================

    df["target_date"] = (
        df["date"] +
        pd.Timedelta(days=7)
    )

    future = df[
        GROUP_COLS +
        ["date", TARGET]
    ].copy()

    future = future.rename(
        columns={
            "date": "target_date",
            TARGET: "target_price"
        }
    )

    df = df.merge(
        future,
        on=GROUP_COLS + ["target_date"],
        how="left",
        validate="one_to_one"
    )

    df = df.dropna(
        subset=["target_price"]
    ).copy()

    # ============================================================
    # CALENDAR-DAY LAGS
    # ============================================================

    for column, days, name in [

        (TARGET, 1, "price_lag_1d"),
        (TARGET, 7, "price_lag_7d"),
        (TARGET, 30, "price_lag_30d"),

        ("arrivals_tonnes", 1, "arrivals_lag_1d"),
        ("arrivals_tonnes", 7, "arrivals_lag_7d"),
        ("arrivals_tonnes", 30, "arrivals_lag_30d"),

    ]:

        if column in df.columns:

            df = add_calendar_lag(
                df,
                column,
                days,
                name
            )

    # ============================================================
    # PRICE CHANGE FEATURES
    # ============================================================

    df["price_pct_change_1d"] = (
        df[TARGET] /
        df["price_lag_1d"] - 1
    )

    df["price_pct_change_7d"] = (
        df[TARGET] /
        df["price_lag_7d"] - 1
    )

    df["price_pct_change_30d"] = (
        df[TARGET] /
        df["price_lag_30d"] - 1
    )

    # ============================================================
    # ROLLING PRICE FEATURES
    # ============================================================

    group = df.groupby(
        GROUP_COLS,
        group_keys=False
    )

    df["price_7obs_mean"] = (
        group[TARGET]
        .transform(
            lambda x:
            x.shift(1)
            .rolling(
                7,
                min_periods=3
            )
            .mean()
        )
    )

    df["price_30obs_mean"] = (
        group[TARGET]
        .transform(
            lambda x:
            x.shift(1)
            .rolling(
                30,
                min_periods=7
            )
            .mean()
        )
    )

    # ============================================================
    # 7-DAY LOG RETURN TARGET
    # ============================================================

    df["target_return"] = (
        np.log(df["target_price"])
        -
        np.log(df[TARGET])
    )

    # ============================================================
    # CALENDAR FEATURES
    # ============================================================

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    df["doy_sin"] = np.sin(
        2 * np.pi *
        df["day_of_year"] /
        365.25
    )

    df["doy_cos"] = np.cos(
        2 * np.pi *
        df["day_of_year"] /
        365.25
    )

    # ============================================================
    # CLEAN INF / NAN
    # ============================================================

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=["target_return"]
    ).copy()

    # ============================================================
    # SAVE
    # ============================================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ============================================================
    # SUMMARY
    # ============================================================

    print("\nRows:", f"{len(df):,}")
    print(
        "Market-variety series:",
        df[GROUP_COLS].drop_duplicates().shape[0]
    )

    print(
        "Date:",
        df["date"].min(),
        "→",
        df["date"].max()
    )

    print(
        "Target date:",
        df["target_date"].min(),
        "→",
        df["target_date"].max()
    )

    print(
        "Missing values:",
        df.isna().sum().sum()
    )

    print("\nSaved:")
    print(OUTPUT_PATH)

    print("\nFEATURE ENGINEERING COMPLETE")


if __name__ == "__main__":
    main()
