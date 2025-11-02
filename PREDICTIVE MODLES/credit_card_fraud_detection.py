# -*- coding: utf-8 -*-
"""
Created on Tue Oct 28 11:42:19 2025

@author: rk797
"""
# credit_card_fraud_detection.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Ensure save folder
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("D:/Deploying Machine Learning/creditcard.csv (1).zip")
df.describe()
df.info()
X = df.drop("Class", axis=1)
y = df["Class"]

# Balance classes
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

# Scale & reduce dimensionality
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_res)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_pca, y_res, test_size=0.2, random_state=42)

# Model
model = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=8, random_state=42)
model.fit(X_train, y_train)

# Predict & evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Credit Card Fraud Detection Confusion Matrix")
plt.show()

# Save artifacts
joblib.dump(model, "models/credit_fraud_xgb.pkl")
joblib.dump(scaler, "models/credit_scaler.pkl")
joblib.dump(pca, "models/credit_pca.pkl")
print("✅ Models saved in 'models/'")
