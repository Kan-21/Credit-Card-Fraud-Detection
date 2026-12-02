"""Tests for chronological dataset preparation."""

import pytest

from fraud_detection.features import (
    create_gold_splits,
    describe_splits,
    verify_disjoint_splits,
)


def test_expected_partitions(sample_transactions):

    splits = create_gold_splits(sample_transactions)

    assert set(splits) == {
        "train",
        "validation",
        "test",
    }


def test_total_rows_preserved(sample_transactions):

    splits = create_gold_splits(sample_transactions)

    total = sum(
        dataset.count()
        for dataset in splits.values()
    )

    assert total == 100


def test_split_sizes(sample_transactions):

    splits = create_gold_splits(sample_transactions)

    assert splits["train"].count() == 60
    assert splits["validation"].count() == 20
    assert splits["test"].count() == 20


def test_deduplication(sample_transactions):

    duplicated = sample_transactions.unionByName(
        sample_transactions
    )

    splits = create_gold_splits(duplicated)

    total = sum(
        dataset.count()
        for dataset in splits.values()
    )

    assert total == 100


def test_chronological_separation(sample_transactions):

    splits = create_gold_splits(sample_transactions)

    verify_disjoint_splits(splits)


def test_overlapping_partitions(sample_transactions):

    splits = create_gold_splits(sample_transactions)

    splits["validation"] = splits["train"]

    with pytest.raises(ValueError, match="overlap"):
        verify_disjoint_splits(splits)


@pytest.mark.parametrize(
    "train_fraction, validation_fraction",
    [
        (0.0, 0.2),
        (-0.1, 0.2),
        (0.8, 0.3),
        (0.6, 0.0),
        (0.6, 0.4),
    ],
)
def test_invalid_split_fractions(
    sample_transactions,
    train_fraction,
    validation_fraction,
):

    with pytest.raises(ValueError):

        create_gold_splits(
            sample_transactions,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
        )


def test_missing_class(sample_transactions):

    legitimate_only = sample_transactions.filter(
        "Class = 0"
    )

    with pytest.raises(ValueError, match="both"):

        create_gold_splits(legitimate_only)


def test_split_statistics(sample_transactions):

    splits = create_gold_splits(sample_transactions)

    statistics = describe_splits(splits)

    assert statistics["train"]["total_rows"] == 60
    assert statistics["train"]["fraud_rows"] == 30
    assert statistics["train"]["fraud_rate"] == 0.5
