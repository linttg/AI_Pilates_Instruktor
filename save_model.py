import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("output/pilates_angles.csv")

df["label"] = df["label"].map({
    "Incorrect": 0,
    "Correct": 1
})

X = df[
    [
        "hip_angle",
        "knee_angle",
        "elbow_angle",
        "neck_angle"
    ]
]

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(
    model,
    "output/pilates_rf_model.pkl"
)

print("Model berhasil disimpan!")