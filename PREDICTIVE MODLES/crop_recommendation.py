# crop_recommendation.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)

df = pd.read_csv("D:/Deploying Machine Learning/Crop_recommendation.csv")

# Encode label
le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

X = df.drop("label", axis=1)
y = df["label"]

# ✅ Feature Scaling (important!)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ✅ Stratified Split (prevents Wheat bias)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ✅ Improved XGBoost Model
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42
)

model.fit(X_train, y_train)

# Prediction & Evaluation
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="GnBu")
plt.title("Crop Recommendation Confusion Matrix")
plt.show()

# ✅ Save Models
joblib.dump(model, "models/crop_recommendation_xgb.pkl")
joblib.dump(le, "models/crop_recommendation_encoder.pkl")
joblib.dump(scaler, "models/crop_recommendation_scaler.pkl")

print("\n✅ Model, Encoder & Scaler Saved Successfully.")
