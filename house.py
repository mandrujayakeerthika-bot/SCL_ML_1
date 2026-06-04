import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load Dataset 
# Replace the dictionary below with: df = pd.read_csv('your_house_data.csv')
data = {
    'sqft': [1500, 2000, 2500, 1800, 1200, 3000, 2200, 2800],
    'bedrooms': [3, 4, 4, 3, 2, 5, 3, 4],
    'bathrooms': [2, 2.5, 3, 2, 1, 3.5, 2, 3],
    'price': [400000, 500000, 600000, 450000, 300000, 700000, 520000, 650000]
}
df = pd.DataFrame(data)

# 2. Select Features and Target
X = df[['sqft', 'bedrooms', 'bathrooms']]
y = df['price']

# 3. Split data into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make Predictions
y_pred = model.predict(X_test)

# 6. Evaluate the Model
print(f"Model Coefficients: {model.coef_}")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R-squared Score: {r2_score(y_test, y_pred):.2f}")

# Example Prediction for a new house
new_house = np.array([[2100, 3, 2]]) # 2100 sqft, 3 bed, 2 bath
prediction = model.predict(new_house)
print(f"\nPredicted price for the new house: ${prediction[0]:,.2f}")