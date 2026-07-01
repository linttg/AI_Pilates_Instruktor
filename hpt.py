# ==========================================
# HYPERPARAMETER TUNING RANDOM FOREST
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("output/pilates_movement_dataset.csv")

print("="*50)
print("DATASET INFORMATION")
print("="*50)
print("Shape :", df.shape)
print(df.head())

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df[['hip_angle', 'knee_angle', 'elbow_angle', 'neck_angle']]
y = df['movement']

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# BASELINE MODEL
# ==========================================

baseline_rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

baseline_rf.fit(X_train, y_train)

y_pred_baseline = baseline_rf.predict(X_test)

baseline_acc = accuracy_score(
    y_test,
    y_pred_baseline
)

print("\n" + "="*50)
print("BASELINE RANDOM FOREST")
print("="*50)
print(f"Accuracy : {baseline_acc:.4f}")

# ==========================================
# HYPERPARAMETER TUNING
# ==========================================

param_grid = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("\nStarting Hyperparameter Tuning...\n")

grid_search.fit(X_train, y_train)

# ==========================================
# BEST MODEL
# ==========================================

best_rf = grid_search.best_estimator_

y_pred_tuned = best_rf.predict(X_test)

tuned_acc = accuracy_score(
    y_test,
    y_pred_tuned
)

# ==========================================
# RESULTS
# ==========================================

print("\n" + "="*50)
print("BEST PARAMETERS")
print("="*50)
print(grid_search.best_params_)

print("\n" + "="*50)
print("MODEL COMPARISON")
print("="*50)
print(f"Baseline Accuracy : {baseline_acc:.4f}")
print(f"Tuned Accuracy    : {tuned_acc:.4f}")
print(f"Improvement       : {(tuned_acc - baseline_acc)*100:.2f}%")

print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(
    y_test,
    y_pred_tuned
))

print("\n" + "="*50)
print("CONFUSION MATRIX")
print("="*50)
print(confusion_matrix(
    y_test,
    y_pred_tuned
))