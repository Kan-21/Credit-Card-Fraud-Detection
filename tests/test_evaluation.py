"""Tests for binary classification evaluation."""

import pytest

from pyspark.ml.linalg import Vectors

from fraud_detection.evaluation import (
    calculate_metrics,
    validate_threshold,
    evaluate_thresholds,
    threshold_metrics,
    find_best_threshold,
    get_probability_scores,
)


@pytest.fixture
def sample_scores(spark):

    return spark.createDataFrame(
        [
            (1, 0.90),
            (1, 0.70),
            (1, 0.20),
            (0, 0.60),
            (0, 0.10),
            (0, 0.05),
        ],
        "label int, score double",
    )


def test_confusion_matrix_calculation():

    result = calculate_metrics(
        threshold=0.5,
        tp=2,
        fp=1,
        fn=1,
        tn=2,
    )

    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)


def test_historical_test_metrics():

    result = calculate_metrics(
        threshold=0.02,
        tp=52,
        fp=3,
        fn=22,
        tn=56667,
    )

    assert result["precision"] == pytest.approx(
        0.9454545454545454
    )

    assert result["recall"] == pytest.approx(
        0.7027027027027027
    )

    assert result["f1"] == pytest.approx(
        0.806201550387597
    )


def test_zero_predicted_positives():

    result = calculate_metrics(
        threshold=1.0,
        tp=0,
        fp=0,
        fn=5,
        tn=95,
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_perfect_classification():

    result = calculate_metrics(
        threshold=0.5,
        tp=10,
        fp=0,
        fn=0,
        tn=90,
    )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_negative_confusion_count():

    with pytest.raises(ValueError):

        calculate_metrics(
            threshold=0.5,
            tp=-1,
            fp=0,
            fn=0,
            tn=10,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        validate_threshold(threshold)


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_valid_threshold_boundaries(threshold):

    assert validate_threshold(threshold) == threshold


def test_single_threshold(sample_scores):

    result = threshold_metrics(
        sample_scores,
        0.5,
    )

    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 2


def test_multiple_thresholds(sample_scores):

    results = evaluate_thresholds(
        sample_scores,
        [0.1, 0.5, 0.8],
    )

    assert len(results) == 3

    assert results[0]["tp"] == 3
    assert results[0]["fp"] == 2

    assert results[1]["tp"] == 2
    assert results[1]["fp"] == 1

    assert results[2]["tp"] == 1
    assert results[2]["fp"] == 0


def test_aggregation_equivalence(sample_scores):

    thresholds = [0.1, 0.2, 0.5, 0.8, 0.9]

    records = sample_scores.collect()

    actual = evaluate_thresholds(
        sample_scores,
        thresholds,
    )

    for threshold, result in zip(thresholds, actual):

        tp = fp = fn = tn = 0

        for row in records:

            predicted = int(
                row["score"] >= threshold
            )

            label = row["label"]

            if label == 1 and predicted == 1:
                tp += 1
            elif label == 0 and predicted == 1:
                fp += 1
            elif label == 1 and predicted == 0:
                fn += 1
            else:
                tn += 1

        assert result["tp"] == tp
        assert result["fp"] == fp
        assert result["fn"] == fn
        assert result["tn"] == tn


def test_empty_threshold_grid(sample_scores):

    with pytest.raises(ValueError):

        evaluate_thresholds(sample_scores, [])


def test_empty_scores(sample_scores):

    with pytest.raises(ValueError, match="empty"):

        evaluate_thresholds(
            sample_scores.limit(0),
            [0.5],
        )


def test_threshold_equality(spark):

    scores = spark.createDataFrame(
        [(1, 0.5), (0, 0.5)],
        "label int, score double",
    )

    result = threshold_metrics(scores, 0.5)

    assert result["tp"] == 1
    assert result["fp"] == 1


@pytest.mark.parametrize(
    "label, score",
    [
        (2, 0.5),
        (None, 0.5),
        (1, None),
        (1, -0.1),
        (1, 1.1),
        (1, float("nan")),
    ],
)
def test_invalid_scores(spark, label, score):

    scores = spark.createDataFrame(
        [(label, score)],
        "label int, score double",
    )

    with pytest.raises(ValueError, match="Invalid"):

        evaluate_thresholds(scores, [0.5])


def test_probability_extraction(spark):

    predictions = spark.createDataFrame(
        [(1, Vectors.dense([0.2, 0.8]))],
        ["Class", "probability"],
    )

    result = get_probability_scores(
        predictions
    ).first()

    assert result["label"] == 1
    assert result["score"] == pytest.approx(0.8)


def test_best_threshold_selection(spark):

    predictions = spark.createDataFrame(
        [
            (1, Vectors.dense([0.1, 0.9])),
            (1, Vectors.dense([0.6, 0.4])),
            (0, Vectors.dense([0.7, 0.3])),
            (0, Vectors.dense([0.9, 0.1])),
        ],
        ["Class", "probability"],
    )

    result = find_best_threshold(
        predictions,
        thresholds=[0.2, 0.4, 0.8],
    )

    assert result["threshold"] == pytest.approx(0.4)
    assert result["f1"] == pytest.approx(1.0)
