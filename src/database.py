import pandas as pd
from sqlalchemy import create_engine, text

from src.config import BASE_DIR, get_database_url

engine = create_engine(get_database_url())


# ============================================================
# CREATE TABLES
# ============================================================

def create_tables():

    with engine.begin() as conn:

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS market_prices (
                id SERIAL PRIMARY KEY,
                date DATE NOT NULL,
                state TEXT,
                district TEXT,
                market TEXT,
                variety TEXT,
                arrivals_tonnes DOUBLE PRECISION,
                min_price_rs_qtl DOUBLE PRECISION,
                modal_price_rs_qtl DOUBLE PRECISION,
                max_price_rs_qtl DOUBLE PRECISION,
                UNIQUE(date, state, district, market, variety)
            );
        """))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS forecasts (
                id SERIAL PRIMARY KEY,
                forecast_date DATE NOT NULL,
                target_date DATE NOT NULL,
                state TEXT,
                district TEXT,
                market TEXT,
                variety TEXT,
                current_price DOUBLE PRECISION,
                predicted_price DOUBLE PRECISION,
                predicted_change_pct DOUBLE PRECISION
            );
        """))

    print("PostgreSQL tables created successfully.")


# ============================================================
# LOAD CLEANED MARKET DATA
# ============================================================

def load_market_data(csv_path):

    print("Loading market data...")

    df = pd.read_csv(csv_path)

    required_columns = [
        "date",
        "state",
        "district",
        "market",
        "variety",
        "arrivals_tonnes",
        "min_price_rs_qtl",
        "modal_price_rs_qtl",
        "max_price_rs_qtl"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in CSV: {missing}"
        )

    df = df[required_columns].copy()

    df["date"] = pd.to_datetime(df["date"])

    # Remove duplicate market records
    df = df.drop_duplicates(
        subset=[
            "date",
            "state",
            "district",
            "market",
            "variety"
        ]
    )

    print(f"Rows to insert: {len(df):,}")

    # Replace existing table data
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE market_prices RESTART IDENTITY"))

    df.to_sql(
        "market_prices",
        engine,
        if_exists="append",
        index=False,
        chunksize=5000,
        method="multi"
    )

    print("Market data loaded successfully.")


# ============================================================
# TEST DATABASE
# ============================================================

def test_connection():

    with engine.connect() as conn:

        result = conn.execute(
            text("SELECT COUNT(*) FROM market_prices")
        )

        count = result.scalar()

        print(f"Market records in PostgreSQL: {count:,}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    create_tables()

    csv_path = BASE_DIR / "data" / "processed" / "agricast_clean.csv"

    if csv_path.exists():

        load_market_data(csv_path)
        test_connection()

    else:

        print(
            f"CSV not found: {csv_path}"
        )
        print(
            "Run data cleaning first to generate agricast_clean.csv."
        )