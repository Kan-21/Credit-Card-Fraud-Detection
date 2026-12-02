# Dataset Information

This project uses the publicly available Credit Card Fraud
Detection dataset provided by the Machine Learning Group
at Université Libre de Bruxelles.

## Download

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download the dataset and extract:

creditcard.csv

Place the file in this directory if local access is needed,
or import it into a Databricks managed table.

## Dataset Characteristics

- 284,807 transactions.
- 492 fraudulent transactions.
- 284,315 legitimate transactions.
- 30 numerical input features.
- Binary classification target.

## Features

- Time: Seconds elapsed since the first transaction.
- V1–V28: Anonymised PCA-transformed features.
- Amount: Transaction amount.
- Class: Binary fraud classification label.

## Data Management

Raw and processed datasets are excluded from version
control.

The original experiment used a Databricks managed table
as its source.

No original transaction records are distributed through
this repository.

Users should obtain the dataset directly from its
original source and comply with its applicable terms.
