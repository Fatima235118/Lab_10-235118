import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

df = pd.read_csv("bank.csv", sep=";")

print("Dataset rows:", len(df))
numeric = ["age", "balance"]
categorical = ["job", "housing"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train/test rows:", len(X_train), "/", len(X_test))
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
model = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])
model.fit(X_train, y_train)

predicted = model.predict(X_test)
probability = model.predict_proba(X_test)[:, 1]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predicted))

print("Precision:", round(precision_score(
    y_test, predicted, zero_division=0
), 3))

print("Recall:", round(recall_score(
    y_test, predicted, zero_division=0
), 3))

print("F1-score:", round(f1_score(
    y_test, predicted, zero_division=0
), 3))

print("ROC-AUC:", round(roc_auc_score(
    y_test, probability
), 3))

print("\nFalse Positive:")
print("The model predicts subscription (yes), but the customer did not subscribe.")

print("\nFalse Negative:")
print("The model predicts no subscription, but the customer actually subscribed.")