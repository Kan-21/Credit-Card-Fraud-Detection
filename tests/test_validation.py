"""Tests for transaction validation and cleaning."""

import pytest

from pyspark.sql import functions as F

from fraud_detection.validation import (
    validate_schema,
    audit_transactions,
    create_silver,
)


def test_valid_schema(sample_transactions):

    validate_schema(sample_transactions)


def test_missing_column_with_metadata(sample_transactions):

    invalid = (
        sample_transactions
        .drop("Amount")
        .withColumn("_source", F.lit("test"))
    )

    with pytest.raises(ValueError, match="Amount"):
        validate_schema(invalid)


def test_non_numeric_column(sample_transactions):

    invalid = sample_transactions.withColumn(
        "Amount",
        F.col("Amount").cast("string"),
    )

    with pytest.raises(TypeError, match="Amount"):
        validate_schema(invalid)


@pytest.mark.parametrize(
    "invalid_record",
    [
        {"Amount": -100.0},
        {"Amount": None},
        {"V1": float("nan")},
        {"V2": None},
        {"Class": 2},
        {"Class": -1},
        {"Class": None},
    ],
)
def test_invalid_transactions(
    transaction_factory,
    invalid_record,
):

    df = transaction_factory([
        {"Time": 1.0},
        {"Time": 2.0, **invalid_record},
    ])

    audit = audit_transactions(df)

    assert audit["total_rows"] == 2
    assert audit["invalid_rows"] == 1

    silver = create_silver(df)

    assert silver.count() == 1


def test_duplicate_detection(transaction_factory):

    df = transaction_factory([
        {"Time": 1.0},
        {"Time": 1.0},
        {"Time": 2.0, "Class": 1},
    ])

    audit = audit_transactions(df)

    assert audit["total_rows"] == 3
    assert audit["exact_duplicate_rows"] == 1
    assert audit["legitimate_rows"] == 2
    assert audit["fraud_rows"] == 1


def test_silver_preserves_duplicates(transaction_factory):

    df = transaction_factory([
        {"Time": 1.0},
        {"Time": 1.0},
    ])

    silver = create_silver(df)

    assert silver.count() == 2


def test_silver_numeric_types(sample_transactions):

    silver = create_silver(sample_transactions)

    assert silver.schema["Amount"].dataType.simpleString() == "double"

    assert silver.schema["Class"].dataType.simpleString() == "int"

    assert "_processed_at" in silver.columns
