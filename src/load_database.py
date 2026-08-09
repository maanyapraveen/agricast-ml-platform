from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from config import get_database_url


BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "agricast_clean.csv"
)


def main():

    print("=" * 70)
    print("LOADING AGRICAST DATA INTO POSTGRESQL")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Read CSV
    # --------------------------------------------------

    print("\nReading CSV...")

    df = pd.read_csv(CSV_PATH)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # Convert date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

    # --------------------------------------------------
    # 2. Create database engine
    # --------------------------------------------------

    engine = create_engine(
        get_database_url(),
        pool_pre_ping=True
    )

    # --------------------------------------------------
    # 3. Create table structure
    # --------------------------------------------------

    print("\nCreating market_prices table...")

    df.head(0).to_sql(
        "market_prices",
        engine,
        if_exists="replace",
        index=False
    )

    print("Table created.")

    # --------------------------------------------------
    # 4. PostgreSQL COPY
    # --------------------------------------------------

    print("\nInserting data using PostgreSQL COPY...")
    print("Please wait...")

    raw_conn = engine.raw_connection()

    try:
        cursor = raw_conn.cursor()

        with open(
            CSV_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            # Skip CSV header
            next(f)

            cursor.copy_expert(
                """
                COPY market_prices
                FROM STDIN
                WITH (
                    FORMAT CSV,
                    NULL '',
                    HEADER FALSE
                )
                """,
                f
            )

        raw_conn.commit()

    except Exception:
        raw_conn.rollback()
        raise

    finally:
        cursor.close()
        raw_conn.close()

    # --------------------------------------------------
    # 5. Verify
    # --------------------------------------------------

    print("\nVerifying...")

    with engine.connect() as conn:

        result = conn.exec_driver_sql(
            "SELECT COUNT(*) FROM market_prices"
        )

        count = result.scalar()

    print("\nRows in PostgreSQL:", count)

    # --------------------------------------------------
    # 6. Final message
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("DATABASE LOAD COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()