import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv(
    "output/pilates_angles.csv"
)

# ==========================
# Label Encoding
# ==========================
df["label"] = df["label"].map({
    "Incorrect": 0,
    "Correct": 1
})

# ==========================
# Features & Target
# ==========================
X = df[
    [
        "hip_angle",
        "knee_angle",
        "elbow_angle",
        "neck_angle"
    ]
]

y = df["label"]

# ==========================
# Train Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# Model
# ==========================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================
y_pred = model.predict(X_test)

# ==========================
# Evaluation
# ==========================
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
