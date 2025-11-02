import pandas as pd
import numpy as np
import joblib, os
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from catboost import CatBoostRegressor, Pool
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_excel("D:/Deploying Machine Learning/crop yield data sheet.xlsx").dropna()

# Identify target column (fix spelling if needed)
target = [col for col in data.columns if "Yield" in col or "Yeild" in col][0]
print("Using Target Column:", target)

X = data.drop(columns=[target])
y = data[target]

# Detect categorical columns automatically
cat_features = [col for col in X.columns if X[col].dtype == "object"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)

# Prepare CatBoost data formats
train_pool = Pool(X_train, y_train, cat_features=cat_features)
test_pool = Pool(X_test, y_test, cat_features=cat_features)

# Best Model for Tabular Agricultural Data
model = CatBoostRegressor(
    iterations=1200,
    learning_rate=0.04,
    depth=8,
    loss_function="RMSE",
    eval_metric="R2",
    random_seed=42,
    verbose=200
)


y_pred = model.predict(X_test)

# Evaluate
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)


print(f"✅ R² Score: {r2:.4f}  (Higher is better)")
print(f"✅ MAE: {mae:.3f} (Lower is better)")

# Plot
plt.figure(figsize=(6,5))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title(f"Actual vs Predicted Crop Yield (R² = {r2:.3f})")
plt.show()

# Save model
os.makedirs("models", exist_ok=True)
model.save_model("models/crop_yield_catboost.cbm")
joblib.dump(cat_features, "models/categorical_columns.pkl")

print("\n✅ Model saved as: models/crop_yield_catboost.cbm")
