import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, recall_score, precision_score, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import FunctionTransformer
from pathlib import Path



# Project: Telco Customer Churn Classification
# This script documents data inspection, EDA, model experiments, and error analysis.
#
# 1. Load Dataset


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

data = pd.read_csv(DATA_PATH)


# 2. Initial Data Inspection


print(data.columns)
print(data.head())
print(data.nunique())


# Convert TotalCharges to numeric; non-numeric entries become missing values.
# The missing values are inspected before being filled with zero.
# 3. Missing Values and Data Type Conversion


print(data.isna().sum())

data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

print(data.loc[data["TotalCharges"].isna(), [
      "customerID", "tenure", "TotalCharges"]])

data["TotalCharges"] = data["TotalCharges"].fillna(0)

print(data.isna().sum())



# Check identifiers, duplicate rows, whitespace, and numerical ranges.
# Duplicate feature rows are inspected but are not removed in this script.
# 4. Data Quality Checks


print(data["customerID"].nunique())
print(data.shape[0])

print(data.duplicated().sum())
print(data.drop(columns=["customerID"]).duplicated().sum())

text_columns = data.select_dtypes(include="object")

for column in text_columns.columns:
    space = (data[column].str.strip() == "").sum()
    print(column, space)

for column in text_columns.columns:
    data[column] = data[column].str.strip()

number_columns = data.select_dtypes(include="number")
for column in number_columns.columns:
    min_num = data[column].min()
    max_num = data[column].max()
    print(column, min_num, max_num)

print(data.loc[(data["tenure"] == 0) & (data["TotalCharges"] != 0), [
      "customerID", "tenure", "TotalCharges"]])

# Optional boxplots for numerical feature inspection
plt.boxplot(data["MonthlyCharges"])
plt.show()
plt.boxplot(data["tenure"])
plt.show()
plt.boxplot(data["TotalCharges"])
plt.show()



# Remove the customer identifier and separate predictors from the target.
# Encode the target as 0 = No churn and 1 = Churn.
# 5. Feature and Target Separation

new_data = data.drop(columns=["customerID"])

print(new_data.shape)
print(new_data.columns.isin(["Churn"]).sum())

x = new_data.drop(columns=["Churn"])
y = new_data["Churn"]

x_text_columns = x.select_dtypes(include=["object", "str"]).columns

y = y.map({"No": 0, "Yes": 1})
print(y.dtypes)


# Explore churn rates and feature distributions before model training.
# These analyses are descriptive and do not establish causal relationships.
# 6. Exploratory Data Analysis (EDA)


print(y.value_counts(normalize=True)*100)

print(new_data.groupby("Contract")["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby("InternetService")["Churn"].value_counts(normalize=True)*100)
new_data["tenure_group"] = pd.cut(new_data["tenure"],bins=[0, 12, 24, 48, 72])
print(new_data.groupby("tenure_group")["Churn"].value_counts(normalize=True)*100)
print(new_data["MonthlyCharges"].describe())
new_data["monthlycharg_group"] = pd.qcut(new_data["MonthlyCharges"], q=4)
print(new_data.groupby("monthlycharg_group")["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby("InternetService")["Contract"].value_counts(normalize=True)*100)
print(new_data.groupby(["monthlycharg_group"])["InternetService"].value_counts(normalize=True)*100)
print(new_data.groupby(["monthlycharg_group"])["Contract"].value_counts(normalize=True)*100)
print(new_data.groupby(["PhoneService"])["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby(["MultipleLines"])["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby(["OnlineSecurity"])["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby(["OnlineSecurity"])["Contract"].value_counts(normalize=True)*100)
print(new_data.groupby(["OnlineSecurity"])["InternetService"].value_counts(normalize=True)*100)

print(new_data.groupby(["OnlineBackup"])["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby(["OnlineBackup"])["Contract"].value_counts(normalize=True)*100)
print(new_data.groupby(["OnlineBackup"])["InternetService"].value_counts(normalize=True)*100)
print(new_data.groupby(["PaymentMethod"])["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby(["PaymentMethod"])["Contract"].value_counts(normalize=True)*100)
print(new_data.groupby(["PaymentMethod"])["InternetService"].value_counts(normalize=True)*100)
print(new_data.groupby(["PaymentMethod"])["monthlycharg_group"].value_counts(normalize=True)*100)

print(new_data.groupby(["TechSupport"])["Churn"].value_counts(normalize=True)*100)
print(new_data.groupby(["TechSupport"])["Contract"].value_counts(normalize=True)*100)

print(number_columns.corr())

duplicated = new_data[new_data.duplicated(keep=False)]

print(duplicated.groupby(list(new_data.columns)).size())


for columns in x.select_dtypes(include="object").columns:
    print(columns)
    print(x[columns].value_counts(normalize=True))


# Keep the class proportions similar in both subsets using stratification.
# 7. Train-Test Split


x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# One-hot encode categorical columns, scale the resulting features, and tune KNN.
# Cross-validation and hyperparameter selection use the training subset only.
# 8. Preprocessing Pipeline and Baseline Model


preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), x_text_columns)],
    remainder="passthrough"
)

pipeline = Pipeline(
    [("preprocessor", preprocessor),
     ("scale", StandardScaler()),
     ("knn", KNeighborsClassifier())
     ])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

param_grid = {
    "knn__n_neighbors": range(1, 73)
}

model = GridSearchCV(
    estimator=pipeline,
    cv=cv,
    param_grid=param_grid,
    scoring="accuracy",
    refit=True
)

model.fit(x_train, y_train)
print(model.best_estimator_)
print(model.best_score_)


# Evaluate the selected baseline estimator on the held-out test subset.
# 9. Baseline Model Evaluation


y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)


# Compare classification thresholds and test removing two features.
# Note: test-set threshold results are exploratory; repeated test use limits
# how independently the test subset can be interpreted.
# 10. Threshold Analysis and Feature Selection Experiments



print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
y_proba = model.predict_proba(x_test)[:,1]
print(y_proba)

for threshold in [0.2, 0.3, 0.4]:
    y_pred_new = (y_proba >= threshold).astype(int)
    print(threshold,classification_report(y_test,y_pred_new))

predict = cross_val_predict(
    estimator=model.best_estimator_,
    X = x_train,
    y = y_train,
    cv=cv,
    method="predict_proba"
)
y_proba_cv = predict[:,1]

for threshold in [0.2, 0.3, 0.4, 0.5]:
    y_pred_new = (y_proba_cv >= threshold).astype(int)
    print(threshold,recall_score(y_train,y_pred_new),precision_score(y_train,y_pred_new))

x_train_test = x_train.copy()
x_train_test = x_train_test.drop(columns=["gender", "Partner"])

x_test_test = x_test.copy()
x_test_test = x_test_test.drop(columns=["gender", "Partner"])


x_text_columns_test = x_train_test.select_dtypes(include="object").columns


preprocessor_test = ColumnTransformer(
    transformers = [
        ("cat",OneHotEncoder(handle_unknown="ignore"), x_text_columns_test)],
    remainder= "passthrough"
)

pipeline_test = Pipeline(
        [("preprocessor",preprocessor_test),
         ("scale", StandardScaler()),
        ("knn",KNeighborsClassifier())
         ])
model_test = GridSearchCV(
    estimator= pipeline_test,
    cv=cv,
    param_grid=param_grid,
    refit=True,
    scoring="accuracy"
)

model_test.fit(x_train_test, y_train)

print(model_test.best_estimator_)
print(model_test.best_score_)

y_pred_test = model_test.predict(x_test_test)

accuracy_test = accuracy_score(y_test, y_pred_test)
print(accuracy_test)
print(classification_report(y_test, y_pred_test))


# Create binary indicators for Fiber optic, month-to-month contracts,
# and their interaction using the training features.
# 11. Feature Engineering

x_train_fe = x_train.copy()

x_test_fe = x_test.copy()


x_train_fe["is_fiber"] = (x_train_fe["InternetService"]
                          == "Fiber optic").astype(int)
x_train_fe["is_monthly"] = (x_train_fe["Contract"]
                            == "Month-to-month").astype(int)
x_train_fe["is_fiber_monthly"] = ((x_train_fe["Contract"] == "Month-to-month") & (
    x_train_fe["InternetService"] == "Fiber optic")).astype(int)

x_text_columns_fiber_monthly = x_train_fe.select_dtypes(
    include="object").columns


# Apply the same feature definitions to the test subset.
# 12. Feature Engineering on Test Data

x_test_fe["is_fiber"] = (x_test_fe["InternetService"]
                         == "Fiber optic").astype(int)
x_test_fe["is_monthly"] = (x_test_fe["Contract"] ==
                           "Month-to-month").astype(int)
x_test_fe["is_fiber_monthly"] = ((x_test_fe["Contract"] == "Month-to-month") & (
    x_test_fe["InternetService"] == "Fiber optic")).astype(int)


# Configure categorical encoding while passing engineered numeric features through.
# 13. Preprocessing for Engineered Features

preprocessor_fiber_monthly = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"),
                   x_text_columns_fiber_monthly)],
    remainder="passthrough"
)



# Test weighting the Fiber and month-to-month indicators separately.
# 14. Individual Feature Weighting Experiments



def FunctionTransform_is_fiber(x):
    x[:,44] *=2
    return x

weight_fiber = FunctionTransformer(FunctionTransform_is_fiber)

pipeline_fiber = Pipeline([
    ("preprocessor",preprocessor_fiber_monthly),
    ("scale",StandardScaler()),
    ("weight_fiber", weight_fiber),
    ("knn",KNeighborsClassifier())
])

model_is_fiber = GridSearchCV(
    estimator= pipeline_fiber,
    cv=cv,
    param_grid=param_grid,
    scoring="accuracy",
    refit=True
)
model_is_fiber.fit(x_train_fe,y_train)

def FunctionTransform_is_monthly(x):
    x[:,45] *=2
    return x

weight_monthly = FunctionTransformer(FunctionTransform_is_monthly)

pipeline_monthly = Pipeline([
    ("preprocessor",preprocessor_fiber_monthly),
    ("scale",StandardScaler()),
    ("weight_monthly", weight_monthly),
    ("knn",KNeighborsClassifier())
])

model_is_monthly = GridSearchCV(
    estimator= pipeline_monthly,
    cv=cv,
    param_grid=param_grid,
    scoring="accuracy",
    refit=True
)

model_is_monthly.fit(x_train_fe,y_train)


# Test weighting the interaction between Fiber optic and month-to-month contract.
# 15. Interaction Feature Weighting


def FunctionTransform_is_monthly_fiber(x):
    x[:, 46] *= 2
    return x


weight_monthly_fiber = FunctionTransformer(FunctionTransform_is_monthly_fiber)

pipeline_monthly_fiber = Pipeline([
    ("preprocessor", preprocessor_fiber_monthly),
    ("scale", StandardScaler()),
    ("weight_monthly_fiber", weight_monthly_fiber),
    ("knn", KNeighborsClassifier())
])

model_is_monthly_fiber = GridSearchCV(
    estimator=pipeline_monthly_fiber,
    cv=cv,
    param_grid=param_grid,
    scoring="accuracy",
    refit=True
)

model_is_monthly_fiber.fit(x_train_fe, y_train)



# Compare the individual-feature experiments with the interaction experiment.
# 16. Evaluation of Interaction Feature Model


print("fiber",model_is_fiber.best_estimator_)
print("fiber",model_is_fiber.best_score_)
y_pred_is_fiber = model_is_fiber.predict(x_test_fe)
print("fiber", accuracy_score(y_test,y_pred_is_fiber))
print(classification_report(y_test,y_pred_is_fiber))

print("monthly",model_is_monthly.best_estimator_)
print("monthly",model_is_monthly.best_score_)
y_pred_is_monthly = model_is_monthly.predict(x_test_fe)
print("monthly", accuracy_score(y_test,y_pred_is_monthly))
print(classification_report(y_test,y_pred_is_monthly))


print("monthlyfiber", model_is_monthly_fiber.best_estimator_)
print("monthlyfiber", model_is_monthly_fiber.best_score_)
y_pred_is_monthly_fiber = model_is_monthly_fiber.predict(x_test_fe)
print("monthlyfiber", accuracy_score(y_test, y_pred_is_monthly_fiber))
print(classification_report(y_test, y_pred_is_monthly_fiber))


# Search KNN neighbor counts and interaction-feature weights.
# Recall is the optimization metric in this experiment.
# 17. Hyperparameter and Feature Weight Search


param_grid_weight_search = {
    "weight_weight_search__kw_args": [{"weight": w}for w in [1, 1.25, 1.5, 2, 3]],
    "knn__n_neighbors": range(1, 73)
}


def FunctionTransform_weight_search(x, weight=1):
    x[:, 46] *= weight
    return x


weight_weight_search = FunctionTransformer(FunctionTransform_weight_search)

pipeline_weight_search = Pipeline([
    ("preprocessor", preprocessor_fiber_monthly),
    ("scale", StandardScaler()),
    ("weight_weight_search", weight_weight_search),
    ("knn", KNeighborsClassifier())
])

model_weight_search = GridSearchCV(
    estimator=pipeline_weight_search,
    cv=cv,
    param_grid=param_grid_weight_search,
    scoring="recall",
    refit=True
)

model_weight_search.fit(x_train_fe, y_train)

print(model_weight_search.best_params_)
print(model_weight_search.best_score_)



# Generate out-of-fold probabilities on training data for error analysis.
# TP = actual churners predicted as churn; FN = actual churners missed by the model.
# 18. Out-of-Fold Predictions and TP/FN Analysis



predict_search_weight = cross_val_predict(
    estimator=model_weight_search.best_estimator_,
    X=x_train_fe,
    y=y_train,
    cv=cv,
    method="predict_proba"
)

y_proba_weight = predict_search_weight[:, 1]

y_pred_train_oof = (y_proba_weight >= 0.5).astype(int)

tp_train = x_train_fe[(y_train == 1) & (y_pred_train_oof == 1)]
fn_train = x_train_fe[(y_train == 1) & (y_pred_train_oof == 0)]

print("TP:", len(tp_train))
print("FN:", len(fn_train))

categorical_columns = x_train_fe.select_dtypes(
    include=["object", "str"]).columns

for col in categorical_columns:
    print(col)
    print("TP:")
    print((tp_train[col].value_counts(normalize=True) * 100))

    print("FN:")
    print((fn_train[col].value_counts(normalize=True) * 100))



# Measure recall among actual churners separately for each InternetService group.
# 19. Recall Analysis by Internet Service

for service in x_train_fe["InternetService"].unique():
    mask = (x_train_fe["InternetService"] == service) & (y_train == 1)

    recall = recall_score(
        y_train[mask],
        y_pred_train_oof[mask]
    )

    print(service, recall)


# Inspect correctly detected and missed DSL churners separately.
# 20. DSL-Specific TP/FN Analysis

dsl_mask = x_train_fe["InternetService"] == "DSL"

tp_dsl = x_train_fe[
    dsl_mask & (y_train == 1) & (y_pred_train_oof == 1)
]

fn_dsl = x_train_fe[
    dsl_mask & (y_train == 1) & (y_pred_train_oof == 0)
]


print("TP:", len(tp_dsl))
print("FN:", len(fn_dsl))


dsl_columns = x_train_fe.select_dtypes(
    include=["object", "str"]).columns.drop("InternetService")

for col in dsl_columns:
    print("TP:")
    print((tp_dsl[col].value_counts(normalize=True) * 100))

    print("FN:")
    print((fn_dsl[col].value_counts(normalize=True) * 100))


# Compare descriptive statistics for DSL true positives and false negatives.
# 21. Numerical Feature Analysis for DSL

numeric_columns = ["tenure", "MonthlyCharges", "TotalCharges"]

print("TP:")
print(tp_dsl[numeric_columns].describe())

print("FN:")
print(fn_dsl[numeric_columns].describe())


# Measure DSL churn recall within each contract category.
# 22. DSL Recall Analysis by Contract

for contract in x_train_fe["Contract"].unique():
    mask = (
        (x_train_fe["InternetService"] == "DSL") &
        (x_train_fe["Contract"] == contract) &
        (y_train == 1)
    )

    recall = recall_score(
        y_train[mask],
        y_pred_train_oof[mask]
    )

    print(contract, recall)
    print(mask.sum())


# Generate baseline out-of-fold class predictions on the training subset.
# 23. Baseline Model OOF Predictions

predict_base = cross_val_predict(
    estimator=model.best_estimator_,
    X=x_train,
    y=y_train,
    cv=cv,
    method="predict"
)


# Compare baseline DSL recall by contract with the weighted-feature experiment.
# 24. Baseline DSL Recall Analysis by Contract

for contract in x_train["Contract"].unique():
    mask = (
        (x_train["InternetService"] == "DSL") &
        (x_train["Contract"] == contract) &
        (y_train == 1)
    )

    recall = recall_score(
        y_train[mask],
        predict_base[mask]
    )

    print(contract, recall, mask.sum())
