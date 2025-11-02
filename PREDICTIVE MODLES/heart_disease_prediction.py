# heart_disease_prediction.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("D:/Deploying Machine Learning/heart.csv")
X = df.drop("target", axis=1)
y = df["target"]

# Balance
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_res)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_res, test_size=0.2, random_state=42)

# Model
model = XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Predict & evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Greens")
plt.title("Heart Disease Confusion Matrix")
plt.show()

# Save
joblib.dump(model, "models/heart_xgb.pkl")
joblib.dump(scaler, "models/heart_scaler.pkl")
print("✅ Models saved in 'models/'")
