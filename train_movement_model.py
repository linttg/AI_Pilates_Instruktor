import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# LOAD DATASET
# ==========================
df = pd.read_csv(
    "output/pilates_movement_dataset.csv"
)

print(df.head())

# ==========================
# FEATURES
# ==========================
X = df[
    [
        "hip_angle",
        "knee_angle",
        "elbow_angle",
        "neck_angle"
    ]
]

y = df["movement"]

# ==========================
# SPLIT
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# MODEL
# ==========================
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# ==========================
# EVALUATION
# ==========================
pred = model.predict(X_test)

print("\nAccuracy:")
print(
    accuracy_score(
        y_test,
        pred
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        pred
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        pred
    )
)

# ==========================
# SAVE MODEL
# ==========================
import joblib

joblib.dump(
    model,
    "output/pilates_movement_model.pkl"
)

print(
    "\nModel disimpan:"
)
print(
    "output/pilates_movement_model.pkl"
)