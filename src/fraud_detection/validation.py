"""Validate and clean credit card transaction data."""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from .ingestion import (
    FEATURE_COLUMNS,
    EXPECTED_COLUMNS,
    TARGET_COLUMN,
)


def validate_schema(df: DataFrame) -> None:
    """Validate required columns and numerical data types."""

    missing = set(EXPECTED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if len(df.columns) != len(set(df.columns)):
        raise ValueError("Duplicate column names detected.")

    for name in EXPECTED_COLUMNS:

        dtype = df.schema[name].dataType

        if not isinstance(dtype, NumericType):
            raise TypeError(
                f"{name} must be numeric. "
                f"Received: {dtype.simpleString()}"
            )


def invalid_condition() -> Column:
    """Build a Spark expression identifying invalid records."""

    condition = (
        F.col(TARGET_COLUMN).isNull()
        | ~F.col(TARGET_COLUMN).isin(0, 1)
    )

    for column in FEATURE_COLUMNS:

        value = F.col(column).cast("double")

        condition = (
            condition
            | value.isNull()
            | F.isnan(value)
        )

    condition = (
        condition
        | (F.col("Amount") < 0)
    )

    return condition


def audit_transactions(df: DataFrame) -> dict:
    """Calculate transaction data-quality metrics."""

    validate_schema(df)

    summary = df.agg(
        F.count("*").alias("total_rows"),

        F.count(
            F.when(invalid_condition(), 1)
        ).alias("invalid_rows"),

        F.count(
            F.when(F.col(TARGET_COLUMN) == 0, 1)
        ).alias("legitimate_rows"),

        F.count(
            F.when(F.col(TARGET_COLUMN) == 1, 1)
        ).alias("fraud_rows"),
    ).first()

    total = int(summary["total_rows"])

    unique_rows = (
        df.select(*EXPECTED_COLUMNS)
        .dropDuplicates()
        .count()
    )

    return {
        "total_rows": total,
        "invalid_rows": int(summary["invalid_rows"]),
        "exact_duplicate_rows": total - unique_rows,
        "legitimate_rows": int(summary["legitimate_rows"]),
        "fraud_rows": int(summary["fraud_rows"]),
    }


def create_silver(df: DataFrame) -> DataFrame:
    """Filter invalid records and standardise numerical types."""

    validate_schema(df)

    cleaned = df.filter(~invalid_condition())

    cleaned = cleaned.withColumns({
        column: F.col(column).cast("double")
        for column in FEATURE_COLUMNS
    })

    return (
        cleaned
        .withColumn(
            TARGET_COLUMN,
            F.col(TARGET_COLUMN).cast("int"),
        )
        .withColumn(
            "_processed_at",
            F.current_timestamp(),
        )
    )
