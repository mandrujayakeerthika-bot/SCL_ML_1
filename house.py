import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# Sample House Dataset
# -----------------------------
data = {
    'Area': [1000,1200,1500,1800,2000,2200,2500,2800,3000,3500],
    'Bedrooms': [2,2,3,3,4,4,4,5,5,6],
    'Bathrooms': [1,2,2,2,3,3,3,4,4,5],
    'Price': [150000,180000,220000,250000,300000,320000,370000,420000,450000,550000]
}

df = pd.DataFrame(data)

# -----------------------------
# Features and Target
# -----------------------------
X = df[['Area', 'Bedrooms', 'Bathrooms']]
y = df['Price']

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print("R² Score :", round(r2_score(y_test, y_pred), 2))
print("RMSE :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

# -----------------------------
# Predict New House
# -----------------------------
area = 2400
bedrooms = 4
bathrooms = 3

predicted_price = model.predict([[area, bedrooms, bathrooms]])

print("\nPredicted House Price")
print("---------------------")
print("Area:", area)
print("Bedrooms:", bedrooms)
print("Bathrooms:", bathrooms)
print("Estimated Price: $", round(predicted_price[0], 2))

# -----------------------------
# GRAPH 1
# Actual vs Predicted
# -----------------------------
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linewidth=2
)
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.grid(True)
plt.show()

# -----------------------------
# GRAPH 2
# Feature Importance
# -----------------------------
features = ['Area', 'Bedrooms', 'Bathrooms']
coefficients = model.coef_

plt.figure(figsize=(8,5))
plt.bar(features, coefficients)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.grid(True)
plt.show()

# -----------------------------
# GRAPH 3
# Area vs Price
# -----------------------------
plt.figure(figsize=(8,5))
plt.scatter(df['Area'], df['Price'])

sorted_area = np.sort(df['Area'])
pred_line = model.predict(
    pd.DataFrame({
        'Area': sorted_area,
        'Bedrooms': [3]*len(sorted_area),
        'Bathrooms': [2]*len(sorted_area)
    })
)

plt.plot(sorted_area, pred_line, linewidth=2)

plt.title("House Area vs Price")
plt.xlabel("Area (sq.ft)")
plt.ylabel("Price")
plt.grid(True)
plt.show()