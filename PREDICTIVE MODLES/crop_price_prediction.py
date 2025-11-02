import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ------------------ Load & Prepare Data ------------------

os.makedirs("models", exist_ok=True)

df = pd.read_csv("D:/Deploying Machine Learning/crop_price_data.csv")

df.rename(columns={'Market_Price': 'price', 'Rainfall_mm': 'rainfall', 'Temperature_C': 'temperature'}, inplace=True)
df['date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01')
df = df.sort_values("date")

df["month"] = df["date"].dt.month
df["rolling_mean"] = df["price"].rolling(window=3).mean().fillna(df["price"].mean())
df["rolling_std"] = df["price"].rolling(window=3).std().fillna(df["price"].std())

df["price_lag_1"] = df["price"].shift(1)
df["price_lag_2"] = df["price"].shift(2)
df["price_lag_3"] = df["price"].shift(3)
df.fillna(method='bfill', inplace=True)

# ------------------ LSTM Model for Time Series Trend ------------------

prices = df["price"].values.reshape(-1, 1)

scaler = MinMaxScaler()
prices_scaled = scaler.fit_transform(prices)

X_seq, y_seq = [], []
sequence_length = 12  # last 12 months sequence

for i in range(sequence_length, len(prices_scaled)):
    X_seq.append(prices_scaled[i-sequence_length:i])
    y_seq.append(prices_scaled[i])

X_seq, y_seq = np.array(X_seq), np.array(y_seq)

lstm_model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
    LSTM(30),
    Dense(1)
])

lstm_model.compile(optimizer="adam", loss="mse")
lstm_model.fit(X_seq, y_seq, epochs=30, batch_size=32, verbose=1)

lstm_predictions_scaled = lstm_model.predict(X_seq)
lstm_predictions = scaler.inverse_transform(lstm_predictions_scaled).flatten()

df["lstm_pred"] = np.nan
df.iloc[sequence_length:, df.columns.get_loc("lstm_pred")] = lstm_predictions
df["lstm_pred"].fillna(df["price"].mean(), inplace=True)

# ------------------ XGBoost Final Hybrid Training ------------------

X = df[[
    "month", "rolling_mean", "rolling_std",
    "price_lag_1", "price_lag_2", "price_lag_3",
    "rainfall", "temperature", "lstm_pred"
]]

y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)

print("\n✅ HYBRID MODEL PERFORMANCE")
print("R² Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

plt.figure(figsize=(7,5))
plt.plot(y_test.values[:50], label="Actual Price")
plt.plot(y_pred[:50], label="Predicted Price")
plt.title("Hybrid Crop Price Prediction (First 50 Samples)")
plt.xlabel("Sample Index")
plt.ylabel("Price")
plt.legend()
plt.show()

joblib.dump(xgb_model, "models/crop_price_hybrid.pkl")
lstm_model.save("models/crop_price_lstm.h5")

print("\n✅ Models Saved:")
print("- models/crop_price_hybrid.pkl  (XGBoost)")
print("- models/crop_price_lstm.h5     (LSTM)")
