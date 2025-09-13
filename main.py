# Import Libraries
import pandas as pd
import datetime
from sklearn.model_selection import train_test_split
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
print("\n")
