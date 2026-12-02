"""Evaluate binary fraud classifiers using PySpark."""

from collections.abc import Iterable

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .ingestion import TARGET_COLUMN


def get_probability_scores(
    predictions: DataFrame,
) -> DataFrame:
    """Extract positive-class probabilities from Spark ML predictions."""

    return predictions.select(
        F.col(TARGET_COLUMN).alias("label"),
        vector_to_array("probability")[1].alias("score"),
    )


def calculate_pr_auc(
    predictions: DataFrame,
) -> float:
    """Calculate area under the precision-recall curve."""

    evaluator = BinaryClassificationEvaluator(
        labelCol=TARGET_COLUMN,
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    )

    return float(evaluator.evaluate(predictions))


def validate_threshold(threshold: float) -> float:
    """Validate a binary classification threshold."""

    threshold = float(threshold)

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    return threshold


def calculate_metrics(
    threshold: float,
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict:
    """Calculate classification metrics from confusion counts."""

    threshold = validate_threshold(threshold)

    if min(tp, fp, fn, tn) < 0:
        raise ValueError(
            "Confusion matrix counts cannot be negative."
        )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_thresholds(
    scores: DataFrame,
    thresholds: Iterable[float],
) -> list[dict]:
    """Evaluate multiple thresholds in one Spark aggregation."""

    thresholds = [
        validate_threshold(value)
        for value in thresholds
    ]

    if not thresholds:
        raise ValueError(
            "At least one threshold is required."
        )

    label = F.col("label")
    score = F.col("score")

    invalid = (
        label.isNull()
        | ~label.isin(0, 1)
        | score.isNull()
        | F.isnan(score)
        | (score < 0)
        | (score > 1)
    )

    expressions = [
        F.count("*").alias("total"),

        F.count(
            F.when(label == 1, 1)
        ).alias("positives"),

        F.count(
            F.when(invalid, 1)
        ).alias("invalid"),
    ]

    for index, threshold in enumerate(thresholds):

        predicted_positive = score >= threshold

        expressions.extend([
            F.count(
                F.when(
                    (label == 1) & predicted_positive,
                    1,
                )
            ).alias(f"tp_{index}"),

            F.count(
                F.when(
                    (label == 0) & predicted_positive,
                    1,
                )
            ).alias(f"fp_{index}"),
        ])

    summary = scores.agg(*expressions).first()

    total = int(summary["total"])
    positives = int(summary["positives"])
    negatives = total - positives

    if total == 0:
        raise ValueError(
            "Cannot evaluate an empty dataset."
        )

    if summary["invalid"]:
        raise ValueError(
            "Invalid labels or probability scores detected."
        )

    results = []

    for index, threshold in enumerate(thresholds):

        tp = int(summary[f"tp_{index}"])
        fp = int(summary[f"fp_{index}"])

        fn = positives - tp
        tn = negatives - fp

        results.append(
            calculate_metrics(
                threshold=threshold,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
            )
        )

    return results


def threshold_metrics(
    scores: DataFrame,
    threshold: float,
) -> dict:
    """Evaluate classification metrics at a single threshold."""

    return evaluate_thresholds(
        scores,
        [threshold],
    )[0]


def find_best_threshold(
    predictions: DataFrame,
    thresholds: Iterable[float] | None = None,
) -> dict:
    """Select the best validation threshold using F1-score."""

    if thresholds is None:

        thresholds = [
            round(i / 100, 2)
            for i in range(1, 100)
        ]

    scores = get_probability_scores(predictions)

    results = evaluate_thresholds(
        scores,
        thresholds,
    )

    return max(
        results,
        key=lambda item: (
            item["f1"],
            item["precision"],
        ),
    )


def evaluate_at_threshold(
    predictions: DataFrame,
    threshold: float,
) -> dict:
    """Evaluate a model using a previously selected threshold."""

    scores = get_probability_scores(predictions)

    metrics = threshold_metrics(
        scores,
        threshold,
    )

    metrics["pr_auc"] = calculate_pr_auc(predictions)

    return metrics
