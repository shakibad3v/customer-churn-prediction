from os import pipe
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from  sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from  sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score , confusion_matrix, classification_report , recall_score, precision_score
from sklearn.model_selection import cross_val_predict
# Load dataset
data = pd.read_csv(r"E:\customer-churn-prediction\data\Telco-Customer-Churn.csv")

# Initial inspection
print(data.columns)
print(data.head())
print(data.nunique())

# Check missing values
print(data.isna().sum())

# Convert TotalCharges to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# Check invalid TotalCharges values
print(data.loc[data["TotalCharges"].isna(), ["customerID", "tenure", "TotalCharges"]])

# Fill missing TotalCharges with 0
data["TotalCharges"] = data["TotalCharges"].fillna(0)

# Check missing values again
print(data.isna().sum())

# Check unique customer IDs
print(data["customerID"].nunique())
print(data.shape[0])

# Check duplicate rows
print(data.duplicated().sum())
print(data.drop(columns=["customerID"]).duplicated().sum())

# Check empty and whitespace-only values
text_columns = data.select_dtypes(include="object")

for column in text_columns.columns:
    space = (data[column].str.strip() == "").sum()
    print(column, space)

# Remove leading and trailing whitespace
for column in text_columns.columns:
    data[column] = data[column].str.strip()


number_columns = data.select_dtypes(include="number")
for column in number_columns.columns:
    min_num = data[column].min()
    max_num = data[column].max()
    print(column, min_num, max_num)


print(data.loc[(data["tenure"] == 0) & (data["TotalCharges"] != 0),["customerID", "tenure", "TotalCharges"]])


"""plt.boxplot(data["MonthlyCharges"])
plt.show()
plt.boxplot(data["tenure"])
plt.show()
plt.boxplot(data["TotalCharges"])
plt.show()"""

new_data = data.drop(columns=["customerID"])

print(new_data.shape)
print(new_data.columns.isin(["Churn"]).sum())

x = new_data.drop(columns=["Churn"])
y = new_data["Churn"]


x_text_columns = x.select_dtypes(include="object").columns





y = y.map({"No":0, "Yes":1})
print(y.dtypes)

"""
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
    print(x[columns].value_counts(normalize=True))"""


x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    stratify = y,
    random_state=42
)

preprocessor = ColumnTransformer(
    transformers = [
        ("cat",OneHotEncoder(handle_unknown="ignore"), x_text_columns)],
    remainder= "passthrough"
)
pipeline = Pipeline(
        [("preprocessor",preprocessor),
         ("scale", StandardScaler()),
        ("knn",KNeighborsClassifier())
         ])

cv = StratifiedKFold(
    n_splits= 5,
    shuffle= True,
    random_state= 42
)
param_grid = {
    "knn__n_neighbors":range(1,73)
}

model = GridSearchCV(
    estimator= pipeline,
    cv = cv,
    param_grid=param_grid,
    scoring= "accuracy",
    refit= True
)

model.fit(x_train,y_train)
print(model.best_estimator_)
print(model.best_score_)

y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test,y_pred)
print(accuracy)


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