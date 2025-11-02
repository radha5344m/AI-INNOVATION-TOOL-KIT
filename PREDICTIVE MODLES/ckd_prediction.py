import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

# Create a directory to save the models
os.makedirs("models", exist_ok=True)

# Load the dataset
df = pd.read_csv("D:/Deploying Machine Learning/kidney_disease.csv")
df.describe()
df.info()

# Preprocess the data
df = df.replace("?", np.nan).dropna()
df = pd.get_dummies(df, drop_first=True)

# Define features (X) and target (y)
# FIX: Use the new column name created by get_dummies
X = df.drop("classification_notckd", axis=1)
y = df["classification_notckd"]


# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

# Initialize and train the XGBoost model
model = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=7, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Plot the confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Purples")
plt.title("CKD Confusion Matrix")
plt.show()

# Save the models
joblib.dump(model, "models/ckd_xgb.pkl")
joblib.dump(scaler, "models/ckd_scaler.pkl")
joblib.dump(pca, "models/ckd_pca.pkl")
print("✅ Models saved in 'models/'")