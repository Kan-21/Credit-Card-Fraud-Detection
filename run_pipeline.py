"""Orchestrate the Databricks fraud detection pipeline."""

import json
import os
import sys
from pathlib import Path

import mlflow
import mlflow.spark

from pyspark.sql import SparkSession


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from fraud_detection.ingestion import (
    read_transaction_table,
    create_bronze,
    save_managed_table,
)

from fraud_detection.validation import (
    audit_transactions,
    create_silver,
)

from fraud_detection.features import (
    create_gold_splits,
    describe_splits,
    verify_disjoint_splits,
)

from fraud_detection.training import (
    train_model,
    MAX_ITERATIONS,
    REGULARIZATION,
)

from fraud_detection.evaluation import (
    calculate_pr_auc,
    find_best_threshold,
    evaluate_at_threshold,
)


COARSE_THRESHOLDS = [
    0.01, 0.05, 0.10, 0.20,
    0.30, 0.40, 0.50, 0.60,
    0.70, 0.80, 0.90, 0.95, 0.99,
]

FINE_THRESHOLDS = [
    round(i / 1000, 3)
    for i in range(1, 51)
]


def run_pipeline(
    spark: SparkSession,
    source_table: str,
    persist_datasets: bool = False,
    evaluate_test: bool = False,
) -> dict:
    """Execute the fraud detection workflow in Databricks."""

    print("\n=== CREDIT CARD FRAUD DETECTION ===")

    catalog, schema, _ = source_table.split(".")

    prefix = f"`{catalog}`.`{schema}`"

    # 1. Ingestion and data quality.
    print("\n[1/7] Loading and auditing transactions...")

    raw = read_transaction_table(
        spark,
        source_table,
    )

    audit = audit_transactions(raw)

    print(json.dumps(audit, indent=2))

    # 2. Bronze and Silver processing.
    print("\n[2/7] Creating Bronze and Silver...")

    bronze = create_bronze(
        raw,
        source=source_table,
    )

    silver = create_silver(bronze)

    # 3. Chronological Gold partitions.
    print("\n[3/7] Preparing Gold datasets...")

    splits = create_gold_splits(silver)

    split_statistics = describe_splits(splits)

    verify_disjoint_splits(splits)

    if persist_datasets:

        save_managed_table(
            bronze,
            f"{prefix}.fraud_bronze",
            mode="overwrite",
        )

        save_managed_table(
            silver,
            f"{prefix}.fraud_silver",
            mode="overwrite",
        )

        for name, dataset in splits.items():

            save_managed_table(
                dataset,
                f"{prefix}.fraud_gold_{name}",
                mode="overwrite",
            )

    train = splits["train"]
    validation = splits["validation"]

    # 4. Model development and comparison.
    print("\n[4/7] Training candidate models...")

    candidates = {}
    results = {}

    configurations = [
        ("unweighted_logistic_regression", False),
        ("weighted_logistic_regression", True),
    ]

    for name, weighted in configurations:

        print(f"\nTraining: {name}")

        model = train_model(
            train,
            weighted=weighted,
        )

        predictions = model.transform(validation)

        pr_auc = calculate_pr_auc(predictions)

        best = find_best_threshold(
            predictions,
            thresholds=COARSE_THRESHOLDS,
        )

        candidates[name] = model

        results[name] = {
            "validation_pr_auc": pr_auc,
            **best,
        }

        with mlflow.start_run(
            run_name=f"{name}_comparison"
        ):

            mlflow.log_params({
                "algorithm": "logistic_regression",
                "class_weighting": weighted,
                "max_iterations": MAX_ITERATIONS,
                "regularization": REGULARIZATION,
                "split_strategy": "chronological",
            })

            mlflow.log_metrics({
                f"validation_{key.removeprefix('validation_')}":
                    float(value)
                for key, value in results[name].items()
            })

    # 5. Model selection and threshold refinement.
    print("\n[5/7] Selecting the final model...")

    winner = max(
        results,
        key=lambda name: results[name]["validation_pr_auc"],
    )

    selected_model = candidates[winner]

    validation_predictions = selected_model.transform(
        validation
    )

    best_refined = find_best_threshold(
        validation_predictions,
        thresholds=FINE_THRESHOLDS,
    )

    selected_threshold = best_refined["threshold"]

    final_selection = {
        "model": winner,
        "threshold": selected_threshold,
        "selection_metric": "validation_pr_auc",
        "threshold_selection_metric": "validation_f1",
        "validation_pr_auc": results[winner]["validation_pr_auc"],
        "validation_metrics": best_refined,
    }

    print(json.dumps(final_selection, indent=2))

    # 6. Model persistence.
    print("\n[6/7] Saving the selected model...")

    volume_name = "fraud_model_artifacts"

    spark.sql(f"""
        CREATE VOLUME IF NOT EXISTS
        `{catalog}`.`{schema}`.`{volume_name}`
    """)

    volume_path = (
        f"/Volumes/{catalog}/{schema}/{volume_name}"
    )

    os.environ["MLFLOW_DFS_TMP"] = volume_path

    with mlflow.start_run(
        run_name=f"final_{winner}"
    ) as run:

        final_run_id = run.info.run_id

        mlflow.log_params({
            "algorithm": "logistic_regression",
            "selected_model": winner,
            "class_weighting": winner.startswith("weighted"),
            "decision_threshold": selected_threshold,
            "regularization": REGULARIZATION,
            "max_iterations": MAX_ITERATIONS,
            "split_strategy": "chronological",
            "deduplication": "exact_full_record",
        })

        mlflow.log_metrics({
            "validation_pr_auc":
                final_selection["validation_pr_auc"],
            "validation_f1": best_refined["f1"],
            "validation_precision": best_refined["precision"],
            "validation_recall": best_refined["recall"],
        })

        model_info = mlflow.spark.log_model(
            selected_model,
            artifact_path="fraud_model",
            dfs_tmpdir=volume_path,
        )

        mlflow.log_dict(
            final_selection,
            "model_configuration.json",
        )

    loaded_model = mlflow.spark.load_model(
        model_info.model_uri,
        dfs_tmpdir=volume_path,
    )

    report = {
        **final_selection,
        "data_audit": audit,
        "split_statistics": split_statistics,
        "candidate_results": results,
        "mlflow_run_id": final_run_id,
        "model_uri": model_info.model_uri,
        "model_reload_verified": True,
        "test_evaluated": False,
    }

    # 7. Optional held-out test evaluation.
    if evaluate_test:

        print("\n[7/7] Evaluating the held-out test set...")

        test_predictions = loaded_model.transform(
            splits["test"]
        )

        test_metrics = evaluate_at_threshold(
            test_predictions,
            selected_threshold,
        )

        report["test_metrics"] = test_metrics
        report["test_evaluated"] = True

    else:

        print("\n[7/7] Test evaluation skipped.")

    # Record the experiment report.
    with mlflow.start_run(run_id=final_run_id):

        if evaluate_test:

            mlflow.log_metrics({
                f"test_{key}": float(value)
                for key, value in report["test_metrics"].items()
            })

        mlflow.set_tags({
            "model_status": (
                "final_evaluated"
                if evaluate_test
                else "validation_complete"
            ),
            "inference_source": "reloaded_mlflow_model",
            "threshold_selection": "validation_only",
        })

        mlflow.log_dict(
            report,
            "pipeline_results.json",
        )

    print("\nPIPELINE COMPLETED")
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":

    raise SystemExit(
        "This pipeline requires a configured Databricks "
        "environment. Import run_pipeline and supply "
        "the existing Spark session."
    )
