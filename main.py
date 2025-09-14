# Import Libraries
import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


# Start Time
print("\nProcess started...")
print(datetime.datetime.now())


# Load the Dataset
df = pd.read_csv("DQN1 Dataset.csv")
print("\nData Loaded")
print(datetime.datetime.now())


# Split healthRiskScore from the features
X = df.drop('healthRiskScore', axis=1)  
y = df['healthRiskScore']


# Split the training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 20% test, 80% training
print(f"\nTraining set shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"Testing set shape: X_test: {X_test.shape}, y_test: {y_test.shape}")
print(datetime.datetime.now())


# Create the Random Forest Regression model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_estimators is the number of trees, n_jobs=-1 uses all processors

# Fit the model 
rf_model.fit(X_train, y_train)

print("\nRandom Forest Regressor model trained and fitted (n_estimators=100).")
print(datetime.datetime.now())


# Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
y_pred_rf = rf_model.predict(X_test)
rf_mse = mean_squared_error(y_test, y_pred_rf)  # MSE
rf_rmse = np.sqrt(rf_mse)  # Square root of MSE
rf_r2 = r2_score(y_test, y_pred_rf)  # R^2

print(f"\nEvaluation Metrics: RMSE={rf_rmse:.2f}, R2={rf_r2:.4f}")
print("\n")