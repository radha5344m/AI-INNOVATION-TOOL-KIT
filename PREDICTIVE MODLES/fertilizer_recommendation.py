import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)

df = pd.read_csv("D:/Deploying Machine Learning/data_core.csv")

le = LabelEncoder()
df["Fertilizer Name"] = le.fit_transform(df["Fertilizer Name"])

X = df.drop("Fertilizer Name", axis=1)
y = df["Fertilizer Name"]

X = pd.get_dummies(X, columns=['Soil Type', 'Crop Type'], drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=6, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="BuPu")
plt.title("Fertilizer Recommendation Confusion Matrix")
plt.show()

joblib.dump(model, "models/fertilizer_xgb.pkl")
joblib.dump(le, "models/fertilizer_encoder.pkl")
print("✅ Models saved in 'models/'")