"""Prepare chronological, model-ready Gold datasets."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .ingestion import EXPECTED_COLUMNS, TARGET_COLUMN


def create_gold_splits(
    silver: DataFrame,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> dict[str, DataFrame]:
    """Deduplicate and partition transactions chronologically."""

    if not (
        0 < train_fraction < 1
        and 0 < validation_fraction < 1
        and train_fraction + validation_fraction < 1
    ):
        raise ValueError(
            "Split fractions must be positive and "
            "their sum must be less than 1."
        )

    # Remove exact repeated records before partitioning.
    # Identical records are not necessarily duplicate
    # source ingestion events.
    model_data = (
        silver.select(*EXPECTED_COLUMNS)
        .dropDuplicates()
    )

    boundaries = model_data.approxQuantile(
        "Time",
        [
            train_fraction,
            train_fraction + validation_fraction,
        ],
        0.0,
    )

    if len(boundaries) != 2:
        raise ValueError(
            "Cannot calculate chronological split boundaries."
        )

    train_boundary, validation_boundary = boundaries

    if train_boundary >= validation_boundary:
        raise ValueError(
            "Insufficient distinct transaction times "
            "for chronological partitioning."
        )

    splits = {
        "train": model_data.filter(
            F.col("Time") <= train_boundary
        ),
        "validation": model_data.filter(
            (F.col("Time") > train_boundary)
            & (F.col("Time") <= validation_boundary)
        ),
        "test": model_data.filter(
            F.col("Time") > validation_boundary
        ),
    }

    for name, dataset in splits.items():

        labels = {
            row[TARGET_COLUMN]
            for row in dataset
            .select(TARGET_COLUMN)
            .distinct()
            .collect()
        }

        if labels != {0, 1}:
            raise ValueError(
                f"{name} must contain both fraud "
                "and legitimate transactions."
            )

    return splits


def describe_splits(
    splits: dict[str, DataFrame],
) -> dict:
    """Report partition sizes and class distributions."""

    statistics = {}

    for name, df in splits.items():

        counts = {
            int(row[TARGET_COLUMN]): int(row["count"])
            for row in df.groupBy(TARGET_COLUMN)
            .count()
            .collect()
        }

        total = sum(counts.values())
        legitimate = counts.get(0, 0)
        fraud = counts.get(1, 0)

        fraud_rate = fraud / total if total else 0.0

        statistics[name] = {
            "total_rows": total,
            "legitimate_rows": legitimate,
            "fraud_rows": fraud,
            "fraud_rate": fraud_rate,
        }

        print(f"\n{name.upper()}")
        print("-" * 35)
        print(f"Total rows: {total:,}")
        print(f"Legitimate: {legitimate:,}")
        print(f"Fraudulent: {fraud:,}")
        print(f"Fraud rate: {fraud_rate:.4%}")

    return statistics


def verify_disjoint_splits(
    splits: dict[str, DataFrame],
) -> None:
    """Verify chronological separation and record uniqueness."""

    names = ["train", "validation", "test"]

    if set(splits) != set(names):
        raise ValueError(
            "Expected train, validation and test partitions."
        )

    time_ranges = {}

    for name in names:

        bounds = splits[name].agg(
            F.min("Time").alias("minimum"),
            F.max("Time").alias("maximum"),
        ).first()

        if (
            bounds["minimum"] is None
            or bounds["maximum"] is None
        ):
            raise ValueError(f"{name} is empty.")

        time_ranges[name] = (
            bounds["minimum"],
            bounds["maximum"],
        )

    for left, right in zip(names, names[1:]):

        if time_ranges[left][1] >= time_ranges[right][0]:
            raise ValueError(
                f"Chronological overlap: {left} / {right}"
            )

    for i, left_name in enumerate(names):

        for right_name in names[i + 1:]:

            overlap = (
                splits[left_name]
                .join(
                    splits[right_name],
                    on=EXPECTED_COLUMNS,
                    how="inner",
                )
                .limit(1)
                .count()
            )

            if overlap:
                raise ValueError(
                    f"Duplicate overlap: "
                    f"{left_name} / {right_name}"
                )

    print("Chronological separation check passed.")
    print("Full-record split overlap check passed.")
