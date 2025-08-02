# Stock Price Prediction using Apple Inc. (AAPL) Data
# Project Title: Predicting Stock Prices with Linear Regression
# Developed by: Sakshi Upadhyay
# Internship: Codic Technology

# Step 1: Import Required Libraries
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Step 2: Load Apple Stock Data (2018–2023)
print("Fetching AAPL stock data...")
data = yf.download('AAPL', start='2018-01-01', end='2023-12-31')

# Step 3: Use 'Open', 'High', 'Low', 'Close' prices
df = data[['Open', 'High', 'Low', 'Close']]
df['Next_Close'] = df['Close'].shift(-1)  # Predict next day's close

# Drop last row (as it has no label)
df = df.dropna()

# Step 4: Define Features and Target
X = df[['Open', 'High', 'Low']]  # Features
y = df['Next_Close']             # Target

# Step 5: Split into Train/Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predict and Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
accuracy = model.score(X_test, y_test)

print(f"\n📊 Model Accuracy (R² Score): {accuracy*100:.2f}%")
print(f"📉 Mean Squared Error: {mse:.4f}")

# Step 8: Show Prediction vs Actual
comparison = pd.DataFrame({'Actual': y_test[:10].values, 'Predicted': y_pred[:10]})
print("\n🔍 Actual vs Predicted Closing Prices (sample):")
print(comparison)

# Step 9: Plot Actual vs Predicted for 50 samples
plt.figure(figsize=(12,6))
plt.plot(y_test[:50].values, label='Actual', marker='o')
plt.plot(y_pred[:50], label='Predicted', marker='x')
plt.title("Apple Stock Price Prediction - Actual vs Predicted")
plt.xlabel("Sample")
plt.ylabel("Closing Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
