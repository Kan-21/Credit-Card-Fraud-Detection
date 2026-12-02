"""Load and persist credit card transaction data using PySpark."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

TARGET_COLUMN = "Class"

EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def validate_columns(df: DataFrame) -> DataFrame:
    """Validate and standardise the raw transaction column order."""

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    unexpected = set(df.columns) - set(EXPECTED_COLUMNS)

    if missing or unexpected:
        raise ValueError(
            "Invalid transaction columns. "
            f"Missing: {sorted(missing)}; "
            f"Unexpected: {sorted(unexpected)}"
        )

    if len(df.columns) != len(set(df.columns)):
        raise ValueError("Duplicate column names detected.")

    return df.select(*EXPECTED_COLUMNS)


def read_transactions(
    spark: SparkSession,
    csv_path: str,
) -> DataFrame:
    """Read transactions from a CSV file."""

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(csv_path)
    )

    return validate_columns(df)


def read_transaction_table(
    spark: SparkSession,
    table_name: str,
) -> DataFrame:
    """Read transactions from a managed Spark table."""

    df = spark.table(table_name)

    return validate_columns(df)


def create_bronze(
    df: DataFrame,
    source: str = "creditcard.csv",
) -> DataFrame:
    """Preserve raw transactions and add ingestion metadata."""

    return (
        df.withColumn(
            "_ingested_at",
            F.current_timestamp(),
        )
        .withColumn(
            "_source",
            F.lit(source),
        )
    )


def save_dataset(
    df: DataFrame,
    destination: str,
    file_format: str = "parquet",
    mode: str = "overwrite",
) -> None:
    """Persist a DataFrame to a filesystem destination."""

    if file_format not in {"parquet", "delta"}:
        raise ValueError("Use 'parquet' or 'delta'.")

    (
        df.write
        .format(file_format)
        .mode(mode)
        .save(destination)
    )


def save_managed_table(
    df: DataFrame,
    table_name: str,
    mode: str = "errorifexists",
) -> None:
    """Persist a DataFrame as a managed Delta table."""

    (
        df.write
        .format("delta")
        .mode(mode)
        .saveAsTable(table_name)
    )
