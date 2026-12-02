"""Shared fixtures for fraud detection tests."""

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from fraud_detection.ingestion import EXPECTED_COLUMNS


@pytest.fixture(scope="session")
def spark():
    """Provide a shared Spark session."""

    from pyspark.sql import SparkSession

    session = SparkSession.getActiveSession()

    if session is not None:
        yield session
        return

    session = (
        SparkSession.builder
        .appName("FraudDetectionTests")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )

    try:
        yield session
    finally:
        session.stop()


@pytest.fixture
def transaction_factory(spark):
    """Create synthetic transaction DataFrames."""

    def create(records):

        rows = []

        for record in records:

            transaction = {
                "Time": 0.0,
                **{
                    f"V{i}": 0.0
                    for i in range(1, 29)
                },
                "Amount": 100.0,
                "Class": 0,
            }

            transaction.update(record)

            rows.append(
                tuple(
                    transaction[column]
                    for column in EXPECTED_COLUMNS
                )
            )

        schema = ", ".join(
            f"{column} "
            f"{'int' if column == 'Class' else 'double'}"
            for column in EXPECTED_COLUMNS
        )

        return spark.createDataFrame(
            rows,
            schema=schema,
        )

    return create


@pytest.fixture
def sample_transactions(transaction_factory):
    """Provide balanced synthetic chronological transactions."""

    records = [
        {
            "Time": float(i),
            "Amount": float(10 + i),
            "Class": i % 2,
        }
        for i in range(1, 101)
    ]

    return transaction_factory(records)
