from collections import Counter
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera import Check
from pandera.errors import SchemaError, SchemaErrors


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "original_dataset.csv"

PRICE_COLUMNS = [
    "min_price_rs_qtl",
    "modal_price_rs_qtl",
    "max_price_rs_qtl",
]

CATEGORICAL_COLUMNS = [
    "state",
    "district",
    "market",
    "variety",
]

REQUIRED_COLUMNS = ["date", *PRICE_COLUMNS, *CATEGORICAL_COLUMNS]
VALIDATION_CHUNK_SIZE = 100_000


def valid_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").notna()


def non_empty_strings(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().ne("")


CRITICAL_SCHEMA = pa.DataFrameSchema(
    {
        "date": pa.Column(
            pa.String,
            nullable=False,
            checks=Check(valid_dates, error="date must contain valid dates"),
        ),
        **{
            column: pa.Column(
                float,
                nullable=False,
                coerce=True,
            )
            for column in PRICE_COLUMNS
        },
        **{
            column: pa.Column(
                pa.String,
                nullable=False,
                coerce=True,
                checks=Check(
                    non_empty_strings,
                    error=f"{column} must not be empty",
                ),
            )
            for column in CATEGORICAL_COLUMNS
        },
    },
    strict=False,
)


QUALITY_SCHEMA = pa.DataFrameSchema(
    {
        "min_price_rs_qtl": pa.Column(
            float,
            checks=Check.greater_than(
                0,
                error="min_price_rs_qtl must be greater than zero",
            ),
        ),
        "modal_price_rs_qtl": pa.Column(
            float,
            checks=Check.greater_than(
                0,
                error="modal_price_rs_qtl must be greater than zero",
            ),
        ),
        "max_price_rs_qtl": pa.Column(
            float,
            checks=Check.greater_than(
                0,
                error="max_price_rs_qtl must be greater than zero",
            ),
        ),
    },
    checks=[
        Check(
            lambda data: (
                (data["min_price_rs_qtl"] <= data["modal_price_rs_qtl"])
                & (data["modal_price_rs_qtl"] <= data["max_price_rs_qtl"])
            ),
            error="price bounds must satisfy min <= modal <= max",
        ),
    ],
    strict=False,
)


def validation_error_message(error: SchemaError | SchemaErrors) -> str:
    failure_cases = getattr(error, "failure_cases", None)

    if failure_cases is None or failure_cases.empty:
        return str(error)

    checks = failure_cases["check"].value_counts().to_dict()
    summary = ", ".join(
        f"{check}: {count} failure(s)"
        for check, count in checks.items()
    )
    return summary


def main():
    print("=" * 70)
    print("AGRICAST RAW DATA VALIDATION")
    print("=" * 70)

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    columns = pd.read_csv(RAW_PATH, nrows=0).columns.tolist()
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(columns))

    if missing_columns:
        raise ValueError(
            "Critical raw-data validation failed. Missing required "
            f"columns: {missing_columns}"
        )

    print(f"Columns: {len(columns)}")

    quality_failures = Counter()
    seen_record_hashes = set()
    duplicate_records = 0
    total_rows = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(RAW_PATH, chunksize=VALIDATION_CHUNK_SIZE),
        start=1,
    ):
        total_rows += len(chunk)

        try:
            CRITICAL_SCHEMA.validate(chunk, lazy=True)
        except (SchemaError, SchemaErrors) as error:
            raise ValueError(
                "Critical raw-data validation failed in "
                f"chunk {chunk_number}. {validation_error_message(error)}"
            ) from error

        try:
            QUALITY_SCHEMA.validate(chunk, lazy=True)
        except (SchemaError, SchemaErrors) as error:
            failure_cases = getattr(error, "failure_cases", None)
            if failure_cases is not None and not failure_cases.empty:
                quality_failures.update(failure_cases["check"])
            else:
                quality_failures["unclassified quality check"] += 1

        record_hashes = pd.util.hash_pandas_object(
            chunk,
            index=False,
        )
        duplicate_records += int(record_hashes.duplicated().sum())
        duplicate_records += sum(
            record_hash in seen_record_hashes
            for record_hash in record_hashes
        )
        seen_record_hashes.update(record_hashes)

    print(f"Rows: {total_rows:,}")
    print("Critical schema checks passed.")

    if duplicate_records:
        quality_failures["duplicate raw records detected"] = (
            duplicate_records
        )

    if quality_failures:
        print(
            "Data-quality issues detected; the following cleaning task "
            "will handle removable records."
        )
        print(
            ", ".join(
                f"{check}: {count} failure(s)"
                for check, count in quality_failures.items()
            )
        )
    else:
        print("Data-quality checks passed.")

    print("RAW DATA VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
