"""Tests for transaction ingestion."""

import pytest

from pyspark.sql import functions as F

from fraud_detection.ingestion import (
    EXPECTED_COLUMNS,
    validate_columns,
    create_bronze,
    save_dataset,
)


def test_valid_columns(sample_transactions):

    result = validate_columns(sample_transactions)

    assert result.columns == EXPECTED_COLUMNS


def test_missing_column(sample_transactions):

    invalid = sample_transactions.drop("Amount")

    with pytest.raises(ValueError, match="Missing"):
        validate_columns(invalid)


def test_unexpected_column(sample_transactions):

    invalid = sample_transactions.withColumn(
        "unexpected",
        F.lit(1),
    )

    with pytest.raises(ValueError, match="Unexpected"):
        validate_columns(invalid)


def test_column_order(sample_transactions):

    reversed_df = sample_transactions.select(
        *reversed(EXPECTED_COLUMNS)
    )

    result = validate_columns(reversed_df)

    assert result.columns == EXPECTED_COLUMNS


def test_bronze_metadata(sample_transactions):

    bronze = create_bronze(
        sample_transactions,
        source="synthetic_test_data",
    )

    assert "_ingested_at" in bronze.columns
    assert "_source" in bronze.columns

    row = bronze.select(
        "_ingested_at",
        "_source",
    ).first()

    assert row["_ingested_at"] is not None
    assert row["_source"] == "synthetic_test_data"


def test_bronze_preserves_rows(sample_transactions):

    bronze = create_bronze(sample_transactions)

    assert bronze.count() == sample_transactions.count()


def test_unsupported_file_format(sample_transactions):

    with pytest.raises(ValueError):
        save_dataset(
            sample_transactions,
            "unused_destination",
            file_format="unsupported",
        )
