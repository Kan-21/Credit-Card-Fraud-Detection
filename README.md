# Scalable Credit Card Fraud Detection

### Databricks | PySpark | Spark MLlib | Delta Lake | MLflow

An end-to-end credit card fraud detection project designed
to address highly imbalanced financial transaction data
using distributed data processing, chronological dataset
partitioning, machine learning and experiment tracking.

The project demonstrates a modular approach to building
a reproducible fraud detection workflow using the
Databricks ecosystem.

---

## Project Highlights

- Processed 284,807 credit card transactions using PySpark.
- Implemented a Bronze, Silver and Gold data architecture.
- Identified 1,081 exact repeated transaction records.
- Applied chronological splitting to reduce temporal leakage.
- Compared weighted and unweighted logistic regression models.
- Selected models using Precision-Recall AUC.
- Optimised the classification threshold using validation F1.
- Tracked experiments and persisted the final model using MLflow.
- Successfully reloaded and evaluated the persisted model.
- Developed reusable Python modules and automated test cases.

---

## Final Model Performance

The selected model was an unweighted logistic regression
classifier with a validation-optimised decision threshold
of 0.02.

| Metric | Validation | Held-out Test |
|---|---:|---:|
| PR-AUC | 0.59216 | 0.77138 |
| Precision | 95.45% | 94.55% |
| Recall | 73.68% | 70.27% |
| F1-score | 83.17% | 80.62% |
| Decision threshold | 0.02 | 0.02 |

The final model correctly identified 52 of 74 fraudulent
transactions in the held-out test dataset, while generating
only three false-positive alerts.

### Test Confusion Matrix

| Actual / Predicted | Legitimate | Fraudulent |
|---|---:|---:|
| Legitimate | 56,667 | 3 |
| Fraudulent | 22 | 52 |

The model demonstrates high fraud-alert precision while
retaining meaningful fraud detection recall.

---

## Business Problem

Credit card fraud detection presents a significant
classification challenge because fraudulent transactions
represent a very small proportion of overall transaction
activity.

Traditional accuracy-based evaluation can be misleading
under extreme class imbalance.

This project focuses on:

- Identifying fraudulent transactions.
- Minimising unnecessary false-positive alerts.
- Evaluating precision and recall trade-offs.
- Preventing temporal and exact-record leakage.
- Maintaining traceable machine learning experiments.

---

## Dataset

The project uses the publicly available Credit Card Fraud
Detection dataset published through Kaggle.

Dataset characteristics:

| Attribute | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud prevalence | 0.1727% |
| Input features | 30 |
| Target variable | Class |
| Invalid records identified | 0 |
| Exact repeated records | 1,081 |
| Unique modelling records | 283,726 |

The dataset contains anonymised PCA-transformed features
V1 through V28, transaction Time, Amount and a binary
fraud label.

- Class 0: Legitimate transaction
- Class 1: Fraudulent transaction

Dataset source:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The raw dataset is excluded from this repository.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| PySpark | Distributed data processing |
| Spark SQL | Data transformation and validation |
| Spark MLlib | Machine learning pipelines |
| Databricks | Managed Spark execution |
| Delta Lake | Persistent data layers |
| Unity Catalog | Managed tables and model artifact storage |
| MLflow | Experiment tracking and model persistence |
| Pandas | Results summarisation |
| Matplotlib | Performance visualisation |
| Pytest | Automated test suite |
| Git and GitHub | Version control and publication |

---

## Pipeline Architecture

```mermaid
flowchart TD
    A[Raw Transaction Dataset] --> B[Bronze Layer]
    B --> C[Data Quality Validation]
    C --> D[Silver Layer]
    D --> E[Exact Record Deduplication]
    E --> F[Chronological Gold Splits]
    F --> G[Training Dataset]
    F --> H[Validation Dataset]
    F --> I[Held-out Test Dataset]
    G --> J[Unweighted Logistic Regression]
    G --> K[Weighted Logistic Regression]
    J --> L[Validation Model Comparison]
    K --> L
    H --> L
    L --> M[Threshold Optimisation]
    M --> N[MLflow Model Persistence]
    N --> O[Reload Persisted Model]
    O --> P[Final Test Evaluation]
    I --> P
    P --> Q[Performance Report]
```

---

## Data Engineering

### Bronze Layer

Preserves raw transaction records and introduces ingestion
metadata for traceability.

### Silver Layer

Applies data-quality validation, including:

- Required-column validation.
- Numerical data-type checks.
- Missing-value detection.
- NaN detection.
- Binary target-label validation.
- Negative transaction amount detection.

Numerical feature types are standardised for downstream
machine learning.

### Gold Layer

Prepares model-ready datasets through:

- Exact full-record deduplication.
- Chronological partitioning.
- Class-distribution checks.
- Cross-partition overlap verification.

The final experiment uses approximately:

- 60% training data.
- 20% validation data.
- 20% held-out test data.

Chronological partitioning preserves the temporal ordering
of transactions rather than randomly distributing future
observations into training data.

---

## Machine Learning Methodology

Two logistic regression configurations were compared:

1. Unweighted logistic regression.
2. Class-weighted logistic regression.

Both configurations use a Spark ML pipeline containing:

- VectorAssembler.
- StandardScaler.
- LogisticRegression.

### Model Configuration

| Parameter | Value |
|---|---|
| Maximum iterations | 100 |
| Regularisation parameter | 0.01 |
| Elastic net parameter | 0.0 |
| Standard deviation scaling | Enabled |
| Mean centring | Disabled |

Class weights were calculated exclusively from training
labels.

Feature scaling was fitted on the training dataset through
the Spark ML pipeline.

---

## Model Comparison

| Model | Validation PR-AUC |
|---|---:|
| Unweighted logistic regression | 0.59216 |
| Weighted logistic regression | 0.43152 |

The unweighted model achieved the stronger validation
PR-AUC and was selected for final evaluation.

This demonstrates that class weighting does not
automatically improve classifier performance and should
be evaluated empirically.

---

## Decision Threshold Optimisation

The default binary classification threshold of 0.5 may
not be appropriate for highly imbalanced fraud detection.

A coarse threshold search was followed by a finer search
over thresholds between 0.001 and 0.050.

The selected threshold was:

**0.02**

Threshold selection was based on validation F1-score,
with precision used as a secondary selection criterion.

The final decision rule is:

- Fraud probability >= 0.02: Fraudulent.
- Fraud probability < 0.02: Legitimate.

The threshold is stored separately from the Spark model.
Inference must explicitly apply this threshold rather
than relying on the model's default prediction column.

---

## MLflow Experiment Tracking

MLflow was used to record:

- Model configurations.
- Training hyperparameters.
- Class-weighting strategy.
- Validation performance.
- Selected decision threshold.
- Final test metrics.
- Model artifacts.
- Experiment configuration.

The final Spark PipelineModel was successfully persisted
and reloaded before the final reported test evaluation.

Final experiment run ID:

`f74e857f1f9142fead67e616fcd12fd4`

Model URI:

`runs:/f74e857f1f9142fead67e616fcd12fd4/fraud_model`

The original model artifact resides in the experiment's
Databricks workspace and is not publicly distributed
through this repository.

---

## Software Engineering

The project separates responsibilities into reusable
Python modules for ingestion, validation, feature
preparation, training and evaluation.

The publication-stage evaluation module includes a
multi-threshold aggregation implementation designed to
evaluate an entire threshold grid in one Spark aggregation
action rather than issuing separate actions per threshold.

For a 50-threshold grid, this reduces the number of
explicit threshold aggregation actions from 50 to 1.

This is an architectural improvement, not a measured
runtime benchmark.

---

## Repository Structure

```text
credit-card-fraud-detection/
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_fraud_data_exploration.ipynb
│   └── 02_fraud_pipeline_validation.ipynb
├── src/
│   └── fraud_detection/
│       ├── __init__.py
│       ├── ingestion.py
│       ├── validation.py
│       ├── features.py
│       ├── training.py
│       └── evaluation.py
├── tests/
│   ├── conftest.py
│   ├── test_ingestion.py
│   ├── test_validation.py
│   ├── test_features.py
│   ├── test_training.py
│   └── test_evaluation.py
├── reports/
│   └── final_model_results.json
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Reproduction Guide

The primary execution environment is Databricks.

1. Download the original dataset from Kaggle.
2. Import the CSV into a Databricks managed table.
3. Upload the Python package and notebooks.
4. Configure the source table and MLflow experiment.
5. Ensure the required Unity Catalog permissions exist.
6. Execute the data exploration and modelling workflow.

The orchestration module also accepts an existing
Databricks Spark session:

```python
from run_pipeline import run_pipeline

report = run_pipeline(
    spark=spark,
    source_table="workspace.default.credit_card_transactions_raw",
    persist_datasets=False,
    evaluate_test=False,
)
```

Dataset persistence and test evaluation are disabled
by default to prevent accidental table overwrites and
unnecessary repeated test evaluation.

---

## Automated Testing

The repository includes pytest test cases covering:

- Transaction schema validation.
- Ingestion metadata.
- Invalid-record detection.
- Duplicate handling.
- Chronological dataset partitioning.
- Class-weight calculation.
- Model pipeline configuration.
- Confusion matrix calculations.
- Threshold optimisation.
- Multi-threshold aggregation equivalence.

The tests use synthetic transaction datasets rather than
the original financial dataset.

---

## Verification Status

The original Databricks experiments successfully completed:

- Data ingestion and exploration.
- Bronze, Silver and Gold processing.
- Candidate model training.
- Validation-based model selection.
- Threshold optimisation.
- MLflow model persistence and reload.
- Held-out test evaluation.

The publication-stage notebooks, refactored Python
modules, orchestration runner and automated tests were
prepared after the original experiments.

Full runtime verification of these revisions remains
pending. The reported performance metrics originate
from the completed Databricks experiment, not from a
subsequent execution of the refactored repository.

---

## Limitations

- The dataset represents a limited historical period.
- Anonymised PCA features restrict business interpretability.
- Exact repeated records may represent genuine repeated
  transactions rather than duplicate ingestion.
- The selected threshold may not generalise to future
  transaction distributions.
- Logistic regression may not capture complex nonlinear
  fraud patterns.
- Exact quantiles and full-record overlap checks may
  become expensive at substantially larger scales.
- The project does not implement real-time production
  inference or fraud monitoring.
- Publication-stage refactoring and tests remain unverified.

---

## Future Improvements

- Cost-sensitive threshold optimisation.
- Gradient-boosted tree model comparison.
- Probability calibration.
- Model explainability.
- Data drift and concept drift monitoring.
- Streaming transaction inference.
- Automated CI/CD validation.

---

## Conclusion

This project demonstrates an end-to-end approach to
financial fraud detection, combining distributed data
engineering, imbalanced classification, chronological
validation and machine learning experiment tracking.

The final model achieved 94.55% precision, 70.27% recall
and 80.62% F1-score on the held-out test dataset.

The project prioritises transparent methodology,
maintainable software architecture and meaningful
evaluation over accuracy alone.

---

## Author

Kanwar Kandolha

Master of Information Technology — Data Science

Interests: Data Science, Machine Learning, Data Engineering
and Applied Artificial Intelligence.
