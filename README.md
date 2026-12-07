# Telco Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn using the Telco Customer Churn dataset.

Customer churn occurs when customers stop using a company's services. The goal of this project is to explore customer behavior, identify patterns associated with churn, and build a machine learning classification model to predict whether a customer is likely to leave.

The project follows an end-to-end workflow, including data inspection, data cleaning, exploratory data analysis (EDA), preprocessing, model training, evaluation, and error analysis.

## Dataset

The dataset contains 7,043 customer records and 21 columns, including customer information, subscribed services, account details, and the target variable (`Churn`).

- **Target variable:** `Churn`
- **Classification task:** Binary classification
- **Target encoding:**
  - `0`: No churn
  - `1`: Churn

## Dataset Source and Access

This project uses the IBM Telco Customer Churn sample dataset.

The original dataset is available in IBM's public GitHub repository:

[IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

The CSV file is not included in this repository. To run the project:

1. Download `Telco-Customer-Churn.csv` from the source above.
2. Create a folder named `data` in the project directory.
3. Place the CSV file inside the `data` folder.

**Note:** The dataset is provided separately from this project. Please review the original source's terms before redistributing the dataset.

### Data Cleaning

The following steps were performed:

- Inspected dataset structure, data types, and missing values.
- Converted `TotalCharges` to a numeric data type.
- Found 11 missing values in `TotalCharges` and replaced them with zero after inspection.
- Checked duplicate records and customer identifiers.
- Checked and removed leading and trailing whitespace from text columns.
- Removed `customerID` from the modeling features.

## Exploratory Data Analysis (EDA)

Exploratory analysis was performed to investigate the relationship between customer characteristics and churn.

Some of the main observations were:

- Customers with month-to-month contracts showed a higher churn rate than customers with longer contracts.
- Fiber optic customers had a higher churn rate than DSL and customers without internet service.
- Customers with shorter tenure were more likely to churn.
- Electronic check payment was associated with a higher churn rate.
- The combination of Fiber optic service and month-to-month contracts was investigated further as a potentially important interaction.

These findings were used to guide later feature engineering experiments.

## Modeling

K-Nearest Neighbors (KNN) was selected as the classification algorithm.

The preprocessing and modeling workflow was implemented using Scikit-learn Pipelines.

### Preprocessing

- One-Hot Encoding for categorical features.
- StandardScaler for feature scaling.
- ColumnTransformer for combining categorical and numerical preprocessing.

### Baseline Model

The dataset was split into training and testing subsets using `train_test_split`, with stratification to preserve the target distribution.

Hyperparameter tuning was performed using:

- `StratifiedKFold` with 5 folds.
- `GridSearchCV`.
- Number of neighbors ranging from 1 to 72.
- Accuracy as the optimization metric.

### Model Experiments

Several experiments were conducted to investigate possible improvements:

1. Baseline KNN model.
2. Feature selection by removing `gender` and `Partner`.
3. Individual feature weighting for Fiber optic and month-to-month contract indicators.
4. Feature engineering using an interaction between Fiber optic service and month-to-month contracts.
5. Hyperparameter and feature-weight search using Recall as the optimization metric.
6. Threshold analysis to investigate the trade-off between Precision and Recall.
7. Out-of-fold prediction analysis to investigate false negatives, particularly among DSL customers.

## Results

The following table summarizes selected experimental results.

| Experiment | Test Accuracy |
|---|---:|
| Baseline KNN | 77.00% |
| Feature selection | 77.79% |
| Fiber feature weighting | 78.07% |
| Month-to-month feature weighting | 77.79% |
| Interaction feature weighting | 78.50% |

The baseline model achieved approximately 79.38% cross-validation accuracy.

In the interaction-weighting experiment, the model achieved approximately 78.50% test accuracy, with a Recall of approximately 59% for the churn class.

A separate hyperparameter and feature-weight search optimized for Recall achieved a best cross-validation Recall of approximately 61.34%.

**Note:** The test subset was used across multiple experiments. Therefore, these test results should be considered exploratory comparisons rather than a final independent performance estimate.

## Error Analysis

Further analysis focused on customers who actually churned but were incorrectly classified as non-churners (False Negatives).

The analysis investigated:

- Differences between True Positives and False Negatives.
- Recall across different internet service categories.
- DSL customer churn predictions.
- DSL churn recall across contract types.
- Numerical feature distributions among correctly and incorrectly classified DSL customers.

The results showed that DSL customers were more difficult for the model to identify, especially those with one-year and two-year contracts.

This highlights an important limitation of the current model and an opportunity for further investigation.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── main.py
│
└── README.md
```

## Limitations and Future Work

- The current model is based on K-Nearest Neighbors.
- The test subset was used for multiple experimental comparisons.
- Recall for some customer groups, particularly DSL customers, remains low.
- Further experiments with other classification algorithms and evaluation strategies could provide additional insights.
- A separate, untouched test set or nested cross-validation would be useful for a more reliable final performance estimate.

## Conclusion

This project provided an opportunity to work through a complete machine learning classification workflow, from raw data inspection to model evaluation and error analysis.

Beyond model accuracy, particular attention was given to understanding prediction errors and identifying customer groups that the model struggles to classify correctly.