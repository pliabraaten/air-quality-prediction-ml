# Import Libraries
import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# Start Time
print("\nProcess started...")
print(datetime.datetime.now())


# Load the Dataset
df = pd.read_csv("DQN1 Dataset.csv")
print("\nData Loaded")
print(datetime.datetime.now())


# Drop Irrelevant Data
print(f"\nShape before dropping irrelevant columns: {df.shape}")
irrelevant_cols = ['datetimeEpoch']
df.drop(columns=irrelevant_cols, inplace=True)

print(f"Dropped irrelevant columns: {irrelevant_cols}")
print(f"Shape after dropping columns: {df.shape}")
print(datetime.datetime.now())


# Split healthRiskScore from the features
X = df.drop('healthRiskScore', axis=1)  
y = df['healthRiskScore']

# Split the training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 20% test, 80% training
print(f"\nTraining set shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"Testing set shape: X_test: {X_test.shape}, y_test: {y_test.shape}")
print(datetime.datetime.now())



# -- RANDOM FOREST -- 
print('\n-- Random Forest Regression Model --')

# Create the Random Forest Regression model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_estimators is the number of trees, n_jobs=-1 uses all processors

# Fit the model 
rf_model.fit(X_train, y_train)

print("Random Forest Regressor trained and fitted (n_estimators=100)")
print(datetime.datetime.now())

# Prediction
y_pred_rf = rf_model.predict(X_test)

# Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
rf_mse = mean_squared_error(y_test, y_pred_rf)  # MSE
rf_rmse = np.sqrt(rf_mse)  # Square root of MSE
rf_r2 = r2_score(y_test, y_pred_rf)  # R^2



# -- GRADIENT BOOSTING --
print('\n-- Gradient Boosting Regression Model --')

# Create the Gradient Boosting Regressor
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Fit the model
gb_model.fit(X_train, y_train)
print("Gradient Boosting Regressor trained and fitted (n_estimators=100, learning_rate=0.1, max_depth=3)")

# Prediction
y_pred_gb = gb_model.predict(X_test)

# Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
gb_mse = mean_squared_error(y_test, y_pred_gb)
gb_rmse = np.sqrt(gb_mse)
gb_r2 = r2_score(y_test, y_pred_gb)



# -- OPTIMIZING RANDOM FOREST --

# GRID SEARCH CROSS VALIDATION OPTIMIZATION
print('\n-- Grid SearchCV Optimization for Random Forest --')

# Create the optimizing Random Forest Regression model
gscv_rf_model = RandomForestRegressor()

# Define the parameter grid to search
hyperParameterGrid = {  # Will run through every combination of these parameters
    'n_estimators': [25, 50, 100],
    'max_depth': [None, 5, 10, 20],  # depth of trees
    'min_samples_split': [2, 3, 4],  # how many samples to split at a node
    'min_samples_leaf': [2, 3, 5]  # how many samples
}

# Perform GridSearchCV - create and fit
rf_GridSearch = GridSearchCV(estimator = gscv_rf_model, param_grid = hyperParameterGrid, cv = 5)  # CV splits data set: training on 4, testing on 5th group
rf_GridSearch.fit(X_train, y_train)
print("GridSearchCV Random Forest created and fitted")
print(datetime.datetime.now())

# Print the best parameters found
print("\nBest Grid Search CV Random Forest parameters found: ", rf_GridSearch.best_params_)
print(datetime.datetime.now())
## Best parameters found:  {'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 50}

# Run predictions
tuned_rf_GSCV = rf_GridSearch.best_estimator_
ytestHat_GSCV = tuned_rf_GSCV.predict(X_test)  # y test hat = predicted output values

# Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
GSCV_mse = mean_squared_error(y_test, ytestHat_GSCV)  # MSE
GSCV_rmse = np.sqrt(GSCV_mse)  # Square root of MSE
GSCV_r2 = r2_score(y_test, ytestHat_GSCV)  # R^2


# RANDOMIZED SEARCH CROSS VALIDATION TECHNIQUE OPTIMIZATION
print('\n-- Randomized SearchCV Optimization for Random Forest --')

# Create the optimizing Random Forest Regression model
rscv_rf_model = RandomForestRegressor()

# Define the parameter grid to search
hyperParameterDistributions = {
    'n_estimators': [25, 50, 75],
    'max_depth': [5, 10, 15],  # depth of trees
    'min_samples_split': [2, 3, 4],  # how many samples to split at a node
    'min_samples_leaf': [2, 3, 4]  # how many samples
}

# Perform Randomized Search CV - create and fit
rf_RandSearch = RandomizedSearchCV(estimator = rscv_rf_model, param_distributions = hyperParameterDistributions, n_iter= 10, cv = 5)  # n_iter -> only looks at combinations of the hyperParameters
rf_RandSearch.fit(X_train, y_train)
print("RandomizedSearchCV Random Forest created and fitted")
print(datetime.datetime.now())

# Print the best parameters found
print("\nBest Randomized Search CV Random Forest parameters found: ", rf_RandSearch.best_params_)
print(datetime.datetime.now())
## Best parameters found:  {'n_estimators': 90, 'min_samples_split': 3, 'min_samples_leaf': 2, 'max_depth': 10}

# Run predictions
tuned_rf_rscv = rf_RandSearch.best_estimator_
ytestHat_rscv = tuned_rf_rscv.predict(X_test)  # y test hat = predicted output values

# Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
rscv_mse = mean_squared_error(y_test, ytestHat_rscv)  # MSE
rscv_rmse = np.sqrt(rscv_mse)  # Square root of MSE
rscv_r2 = r2_score(y_test, ytestHat_rscv)  # R^2



# -- OPTIMIZING GRADIENT BOOSTING --

# GRID SEARCH CROSS VALIDATION OPTIMIZATION
print('\n-- Grid SearchCV Optimization for Gradient Boosting --')

# Create the optimizing Gradient Boosting Regression model
gscv_gb_model = GradientBoostingRegressor()

# Define the parameter grid to search
gb_hyperParameterGrid = {  # Will run through every combination of these parameters
    'n_estimators': [25, 50, 100],
    'max_depth': [None, 5, 10, 20],  # depth of trees
    'min_samples_split': [2, 3, 4],  # how many samples to split at a node
    'min_samples_leaf': [2, 3, 5]  # how many samples
}

# Perform GridSearchCV - create and fit
gb_GridSearch = GridSearchCV(estimator = gscv_gb_model, param_grid = gb_hyperParameterGrid, cv = 5)  # CV splits data set: training on 4, testing on 5th group
gb_GridSearch.fit(X_train, y_train)
print("GridSearchCV Gradient Boosting created and fitted")
print(datetime.datetime.now())

# Print the best parameters found
print("\nBest Grid SearchCV Gradient Boosting parameters found: ", gb_GridSearch.best_params_)
print(datetime.datetime.now())

# Run predictions
tuned_gb_GSCV = gb_GridSearch.best_estimator_
ytestHat_gb_GSCV = tuned_gb_GSCV.predict(X_test)  # y test hat = predicted output values

# Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
GSCV_gb_mse = mean_squared_error(y_test, ytestHat_gb_GSCV)  # MSE
GSCV_gb_rmse = np.sqrt(GSCV_gb_mse)  # Square root of MSE
GSCV_gb_r2 = r2_score(y_test, ytestHat_gb_GSCV)  # R^2


# RANDOMIZED SEARCH CROSS VALIDATION TECHNIQUE OPTIMIZATION
print('\n-- Randomized SearchCV Optimization for Gradient Boosting --')

# Create the optimizing Gradient Boosting Regression model
rscv_gb_model = GradientBoostingRegressor()

# Define the parameter grid to search
gb_hyperParameterDistributions = {
    'n_estimators': [25, 50, 75],
    'max_depth': [5, 10, 15],  # depth of trees
    'min_samples_split': [2, 3, 4],  # how many samples to split at a node
    'min_samples_leaf': [2, 3, 4]  # how many samples
}

# Perform Randomized Search CV - create and fit
gb_RandSearch = RandomizedSearchCV(estimator = rscv_gb_model, param_distributions = gb_hyperParameterDistributions, n_iter= 10, cv = 5)  # n_iter -> only looks at combinations of the hyperParameters
gb_RandSearch.fit(X_train, y_train)
print("RandomizedSearchCV Gradient Boosting created and fitted")
print(datetime.datetime.now())

# Print the best parameters found
print("\nBest Randomized SearchCV Graident Boosting parameters found: ", gb_RandSearch.best_params_)
print(datetime.datetime.now())
## Best parameters found:  {'n_estimators': 90, 'min_samples_split': 3, 'min_samples_leaf': 2, 'max_depth': 10}

# Run predictions
tuned_gb_rscv = gb_RandSearch.best_estimator_
ytestHat_gb_rscv = tuned_gb_rscv.predict(X_test)  # y test hat = predicted output values

# Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
rscv_gb_mse = mean_squared_error(y_test, ytestHat_gb_rscv)  # MSE
rscv_gb_rmse = np.sqrt(rscv_gb_mse)  # Square root of MSE
rscv_gb_r2 = r2_score(y_test, ytestHat_gb_rscv)  # R^2





# # -- EVALUATION METRICS
print("\n-- Evaluation metrics: --")

print(f"Random Forest metrics before optimization: RMSE={rf_rmse:.2f}, R2={rf_r2:.4f}")

print(f"Grid Search CV Random Forest: RMSE={GSCV_rmse:.2f}, R2={GSCV_r2:.4f}")
print(f"Randomized Search CV Random Forest: RMSE={rscv_rmse:.2f}, R2={rscv_r2:.4f}")

print(f"\nGradient Boosting metrics before optimization: RMSE={gb_rmse:.2f}, R2={gb_r2:.4f}")

print(f"Grid Search CV Gradient Boosting: RMSE={GSCV_gb_rmse:.2f}, R2={GSCV_gb_r2:.4f}")
print(f"Randomized Search CV Gradient Boosting: RMSE={rscv_gb_rmse:.2f}, R2={rscv_gb_r2:.4f}")

print(datetime.datetime.now()) 