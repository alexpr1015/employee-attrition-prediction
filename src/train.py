# Employee Attrition Prediction using Logistic Regression

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

# Load dataset
data_path = os.path.join("data", "employee_attrition_dataset.csv")
df = pd.read_csv(data_path)
print(df.head())
os.makedirs("outputs", exist_ok=True)

# Drop Unwanted Columns
df.drop(["Employee_ID"], axis=1, inplace=True)

# Encode Categorical Columns
le = LabelEncoder()
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = le.fit_transform(df[col])

# Features & Target
X = df.drop("Attrition", axis=1)   # Features
y = df["Attrition"]               # Target (0 = Stayed, 1 = Left)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Logistic Regression Model
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)

# Predictions
y_pred = log_reg.predict(X_test)

# Evaluation
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"])
plt.title("Confusion Matrix - Employee Attrition")
plt.show()

plt.savefig(os.path.join("outputs", "confusion_matrix.png"))
plt.close()


# Feature Importance (Coefficients)
coefficients = pd.Series(log_reg.coef_[0], index=X.columns)
coefficients.sort_values().plot(kind="barh",figsize=(10, 6))

plt.title("Feature Importance - Logistic Regression Coefficients")
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.show()

plt.savefig(os.path.join("outputs", "feature_importance.png"))
plt.close()