"""Train Spark MLlib fraud detection models."""

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .ingestion import FEATURE_COLUMNS, TARGET_COLUMN


MAX_ITERATIONS = 100
REGULARIZATION = 0.01
ELASTIC_NET_PARAM = 0.0


def get_class_counts(
    train: DataFrame,
) -> dict[int, int]:
    """Validate training labels and return class frequencies."""

    counts = {
        row[TARGET_COLUMN]: int(row["count"])
        for row in train.groupBy(TARGET_COLUMN)
        .count()
        .collect()
    }

    if set(counts) != {0, 1}:
        raise ValueError(
            "Training data must contain exactly "
            "the binary labels 0 and 1."
        )

    return {
        int(label): count
        for label, count in counts.items()
    }


def calculate_class_weights(
    train: DataFrame,
) -> dict[int, float]:
    """Compute balanced weights using training labels only."""

    counts = get_class_counts(train)

    total = sum(counts.values())

    return {
        label: total / (2 * count)
        for label, count in counts.items()
    }


def build_pipeline(
    weighted: bool = False,
) -> Pipeline:
    """Construct a logistic regression pipeline."""

    assembler = VectorAssembler(
        inputCols=FEATURE_COLUMNS,
        outputCol="raw_features",
        handleInvalid="error",
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withStd=True,
        withMean=False,
    )

    classifier_options = {
        "featuresCol": "features",
        "labelCol": TARGET_COLUMN,
        "maxIter": MAX_ITERATIONS,
        "regParam": REGULARIZATION,
        "elasticNetParam": ELASTIC_NET_PARAM,
    }

    if weighted:
        classifier_options["weightCol"] = "class_weight"

    classifier = LogisticRegression(
        **classifier_options
    )

    return Pipeline(
        stages=[
            assembler,
            scaler,
            classifier,
        ]
    )


def train_model(
    train: DataFrame,
    weighted: bool = False,
) -> PipelineModel:
    """Fit a weighted or unweighted Spark ML pipeline."""

    if weighted:

        weights = calculate_class_weights(train)

        train = train.withColumn(
            "class_weight",
            F.when(
                F.col(TARGET_COLUMN) == 1,
                F.lit(weights[1]),
            ).otherwise(
                F.lit(weights[0])
            ),
        )

        print("Balanced class weights:", weights)

    else:
        get_class_counts(train)

    pipeline = build_pipeline(weighted=weighted)

    return pipeline.fit(train)
