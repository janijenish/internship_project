# ================================
# House Price Prediction Project
# Linear Regression Model
# ================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 2. Load Dataset
df = pd.read_csv("train.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())


# 3. Select Important Features
features = [
    "OverallQual",     # Overall quality
    "GrLivArea",       # Living area size
    "TotalBsmtSF",     # Basement size
    "BedroomAbvGr",    # Number of bedrooms
    "FullBath",        # Number of bathrooms
    "YearBuilt"        # Year built
]

target = "SalePrice"

df = df[features + [target]]


# 4. Handle Missing Values
df.fillna(df.median(), inplace=True)

print("\nMissing values handled successfully")


# 5. Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()


# 6. Split Data into Features and Target
X = df.drop(target, axis=1)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nData Split Completed")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# 7. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully")


# 8. Make Predictions
y_pred = model.predict(X_test)


# 9. Evaluate Model Performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")


# 10. Predict Price for a New House
# Example input: [OverallQual, GrLivArea, TotalBsmtSF, BedroomAbvGr, FullBath, YearBuilt]
new_house = np.array([[7, 1800, 900, 3, 2, 2015]])

predicted_price = model.predict(new_house)

print("\nPredicted Price for New House:")
print(f"₹ {predicted_price[0]:.2f}")


# 11. Plot Actual vs Predicted Prices
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
