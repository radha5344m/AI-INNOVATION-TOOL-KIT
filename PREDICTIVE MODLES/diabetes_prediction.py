import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve
from catboost import CatBoostClassifier

# Create model directory
os.makedirs("models", exist_ok=True)

# Load Dataset
df = pd.read_csv("C:/Users/rk797/Downloads/diabetes.csv")

# Fill Missing Values (safe & correct)
for col in df.columns:
    df[col].fillna(df[col].median(), inplace=True)

# Features & Target
X = df.drop("outcome", axis=1)
y = df["outcome"]

# Train-Test Split (stratified to maintain class ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# CatBoost Model (No scaling required!)
model = CatBoostClassifier(
    iterations=700,
    learning_rate=0.04,
    depth=7,
    loss_function="Logloss",
    eval_metric="Accuracy",
    class_weights=[1, 2],     # Fixes imbalance
    random_seed=42,
    verbose=0
)

print("\nTraining CatBoost model...\n")
model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# ======== Probability Prediction for Threshold Tuning ========
y_prob = model.predict_proba(X_test)[:, 1]

# Find Best Decision Threshold (instead of 0.5)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
optimal_idx = np.argmax(tpr - fpr)
best_threshold = thresholds[optimal_idx]

print(" Optimal Probability Threshold:", round(best_threshold, 4))

# Apply threshold
y_pred = (y_prob >= best_threshold).astype(int)

# ======== Evaluation ========
print("\n Final Accuracy:", accuracy_score(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Purples")
plt.title("Diabetes Prediction Confusion Matrix (Optimized Threshold)")
plt.show()

# ======== Save Model ========
joblib.dump(model, "models/diabetes_model_catboost.pkl")
joblib.dump(best_threshold, "models/diabetes_threshold.pkl")

print("\n Saved: models/diabetes_model_catboost.pkl")
print(" Saved: models/diabetes_threshold.pkl")
