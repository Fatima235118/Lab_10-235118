import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_remaining, y_train, y_remaining = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_remaining, y_remaining,
    test_size=0.50,
    random_state=42,
    stratify=y_remaining
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
candidates = [
    ("KNN", 3),
    ("KNN", 5),
    ("KNN", 9),
    ("Tree", 3),
    ("Tree", 5),
    ("Tree", 8)
]

results = []
for name, setting in candidates:

    if name == "KNN":
        classifier = KNeighborsClassifier(n_neighbors=setting)

    else:
        classifier = DecisionTreeClassifier(
            max_depth=setting,
            random_state=42
        )

    model = Pipeline([
        ("prepare", preprocessing),
        ("model", classifier)
    ])

    model.fit(X_train, y_train)

    predicted = model.predict(X_val)

    validation_f1 = f1_score(
        y_val, predicted, zero_division=0
    )

    results.append((name, setting, validation_f1))

    print(name, setting, "Validation F1:",
          round(validation_f1, 3))
best = max(results, key=lambda x: x[2])

print("\nBest Candidate:")
print(best[0], "Setting:", best[1])
print("Best Validation F1:", round(best[2], 3))

if best[0] == "KNN":

    classifier = KNeighborsClassifier(
        n_neighbors=best[1]
    )

else:

    classifier = DecisionTreeClassifier(
        max_depth=best[1],
        random_state=42
    )

best_model = Pipeline([
    ("prepare", preprocessing),
    ("model", classifier)
])

best_model.fit(X_train, y_train)
predicted = best_model.predict(X_test)
probability = best_model.predict_proba(X_test)[:, 1]

print("\nFinal Test Results")
print("Confusion Matrix:")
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

print("\nConclusion:")
print("False negatives are customers who actually subscribed but")
print("were predicted as no. Recall measures how many actual yes")
print("customers the model successfully identifies.")