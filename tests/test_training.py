"""Tests for fraud model training configuration."""

import pytest

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler

from fraud_detection.ingestion import FEATURE_COLUMNS

from fraud_detection.training import (
    calculate_class_weights,
    get_class_counts,
    build_pipeline,
)


def test_class_counts(sample_transactions):

    counts = get_class_counts(sample_transactions)

    assert counts == {0: 50, 1: 50}


def test_balanced_class_weights(sample_transactions):

    weights = calculate_class_weights(
        sample_transactions
    )

    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(1.0)


def test_imbalanced_class_weights(transaction_factory):

    records = [
        {"Time": float(i), "Class": 0}
        for i in range(90)
    ]

    records += [
        {"Time": float(i), "Class": 1}
        for i in range(90, 100)
    ]

    df = transaction_factory(records)

    weights = calculate_class_weights(df)

    assert weights[0] == pytest.approx(100 / 180)
    assert weights[1] == pytest.approx(5.0)

    assert weights[1] > weights[0]


def test_single_class_rejected(sample_transactions):

    df = sample_transactions.filter("Class = 0")

    with pytest.raises(ValueError):

        calculate_class_weights(df)


def test_pipeline_stages(spark):

    stages = build_pipeline().getStages()

    assert len(stages) == 3

    assert isinstance(stages[0], VectorAssembler)
    assert isinstance(stages[1], StandardScaler)
    assert isinstance(stages[2], LogisticRegression)


def test_feature_configuration(spark):

    assembler = build_pipeline().getStages()[0]

    assert assembler.getInputCols() == FEATURE_COLUMNS

    assert len(assembler.getInputCols()) == 30


def test_scaler_configuration(spark):

    scaler = build_pipeline().getStages()[1]

    assert scaler.getWithStd() is True
    assert scaler.getWithMean() is False


def test_classifier_hyperparameters(spark):

    classifier = build_pipeline().getStages()[2]

    assert classifier.getMaxIter() == 100
    assert classifier.getRegParam() == pytest.approx(0.01)
    assert classifier.getElasticNetParam() == pytest.approx(0.0)


def test_weighted_pipeline(spark):

    classifier = build_pipeline(
        weighted=True
    ).getStages()[2]

    assert classifier.getWeightCol() == "class_weight"


def test_unweighted_pipeline(spark):

    classifier = build_pipeline(
        weighted=False
    ).getStages()[2]

    assert not classifier.isSet(classifier.weightCol)
