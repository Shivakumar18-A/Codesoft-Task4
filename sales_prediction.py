# SALES PREDICTION USING PYTHON

# Importing Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm

# Load Dataset
advertising = pd.read_csv("advertising.csv")

# Display First 5 Rows
print("First 5 Records:")
print(advertising.head())

# Dataset Information
print("\nDataset Shape:", advertising.shape)
print("\nDataset Information:")
print(advertising.info())

print("\nStatistical Summary:")
print(advertising.describe())

print("\nMissing Values:")
print(advertising.isnull().sum())

# Exploratory Data Analysis
sns.pairplot(advertising)
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x='TV', y='Sales', data=advertising)
plt.title("TV Advertising vs Sales")
plt.show()

# Define Features and Target Variable
X = advertising[['TV']]
y = advertising['Sales']

# Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=100
)

# Add Constant for Intercept
X_train_sm = sm.add_constant(X_train)

# Build Linear Regression Model
model = sm.OLS(y_train, X_train_sm).fit()

# Model Summary
print("\nLinear Regression Model Summary:")
print(model.summary())

# Predictions
X_test_sm = sm.add_constant(X_test)
y_pred = model.predict(X_test_sm)

# Model Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("RMSE :", rmse)
print("R2 Score :", r2)

# Regression Equation
print("\nRegression Equation:")
print(f"Sales = {model.params[0]:.3f} + {model.params[1]:.3f} * TV")

# Visualize Actual vs Predicted
plt.figure(figsize=(8,5))
plt.scatter(X_test, y_test, label='Actual Sales')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("TV Advertising Spend")
plt.ylabel("Sales")
plt.title("Sales Prediction using Linear Regression")
plt.legend()
plt.show()