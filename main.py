# Import Libraries
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
import shap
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
irrelevant_cols = ['datetimeEpoch', 'isWeekend']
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


# -- OPTIMIZING RANDOM FOREST --

# # GRID SEARCH CROSS VALIDATION OPTIMIZATION
# print('\n-- Grid SearchCV Optimization for Random Forest --')

# # Create the optimizing Random Forest Regression model
# gscv_rf_model = RandomForestRegressor()

# # Define the parameter grid to search
# hyperParameterGrid = {  # Will run through every combination of these parameters
#     'n_estimators': [25, 50, 100],
#     'max_depth': [None, 5, 10, 20],  # depth of trees
#     'min_samples_split': [2, 3, 4],  # how many samples to split at a node
#     'min_samples_leaf': [2, 3, 5]  # how many samples
# }

# # Perform GridSearchCV - create and fit
# rf_GridSearch = GridSearchCV(estimator = gscv_rf_model, param_grid = hyperParameterGrid, cv = 5)  # CV splits data set: training on 4, testing on 5th group
# rf_GridSearch.fit(X_train, y_train)
# print("GridSearchCV Random Forest created and fitted")
# print(datetime.datetime.now())

# # Print the best parameters found
# print("\nBest Grid Search CV Random Forest parameters found: ", rf_GridSearch.best_params_)
# print(datetime.datetime.now())
# ## Best Grid Search CV Random Forest parameters found:  {'max_depth': None, 'min_samples_leaf': 2, 'min_samples_split': 4, 'n_estimators': 100}

# # Run predictions
# tuned_rf_GSCV = rf_GridSearch.best_estimator_
# ytestHat_GSCV = tuned_rf_GSCV.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# GSCV_mse = mean_squared_error(y_test, ytestHat_GSCV)  # MSE
# GSCV_rmse = np.sqrt(GSCV_mse)  # Square root of MSE
# GSCV_r2 = r2_score(y_test, ytestHat_GSCV)  # R^2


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
## Best Randomized Search CV Random Forest parameters found:  {'n_estimators': 75, 'min_samples_split': 4, 'min_samples_leaf': 2, 'max_depth': 15}

# Run predictions
tuned_rf_rscv = rf_RandSearch.best_estimator_
ytestHat_rscv = tuned_rf_rscv.predict(X_test)  # y test hat = predicted output values

# Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
rscv_mse = mean_squared_error(y_test, ytestHat_rscv)  # MSE
rscv_rmse = np.sqrt(rscv_mse)  # Square root of MSE
rscv_r2 = r2_score(y_test, ytestHat_rscv)  # R^2


# # -- REGULARIZING RANDOM FOREST MODEL --

# # GRID SEARCHCV RANDOM FOREST REGULARIZATION 1
# print('\n-- Regularizing Grid SearchCV Random Forest --')

# # GSCV RANDOM FOREST REGULARIZATION MODEL 1
# # Create copy
# GSCV_rf_reg1_best_params = rf_GridSearch.best_params_

# # Reduce tree depth
# GSCV_rf_reg1_best_params['max_depth'] = 5  # Regularized from max_depth: None

# # Print updated, regularized parameters
# print("Regularized 1 GSCV Random Forest Parameters", GSCV_rf_reg1_best_params)

# # Create new GSCV model with regularized parameters
# rf_GridSearch_reg1 = RandomForestRegressor(**GSCV_rf_reg1_best_params)

# # Print all parameters
# print("Regularized 1 GCSV Random Forest Model (all) Parameters", rf_GridSearch_reg1.get_params())

# # Fit to training data
# rf_GridSearch_reg1.fit(X_train, y_train)

# # Run predictions
# ytestHat_GSCV_rf_reg1 = rf_GridSearch_reg1.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# GSCV_rf_reg1_mse = mean_squared_error(y_test, ytestHat_GSCV_rf_reg1)  # MSE
# GSCV_rf_reg1_rmse = np.sqrt(GSCV_rf_reg1_mse)  # Square root of MSE
# GSCV_rf_reg1_r2 = r2_score(y_test, ytestHat_GSCV_rf_reg1)  # R^2
# print(datetime.datetime.now()) 


# # GSCV RANDOM FOREST REGULARIZATION MODEL 2
# # Create copy
# GSCV_rf_reg2_best_params = rf_GridSearch.best_params_

# # Change min_samples_leaf
# GSCV_rf_reg2_best_params['min_samples_leaf'] = 3  # Regularized from min_samples_leaf: 2

# # Print updated, regularized parameters
# print("Regularized 2 GSCV Random Forest Parameters", GSCV_rf_reg2_best_params)

# # Create new GSCV model with regularized parameters
# rf_GridSearch_reg2 = RandomForestRegressor(**GSCV_rf_reg2_best_params)

# # Print all parameters
# print("Regularized 2 GCSV Random Forest Model (all) Parameters", rf_GridSearch_reg2.get_params())

# # Fit to training data
# rf_GridSearch_reg2.fit(X_train, y_train)

# # Run predictions
# ytestHat_GSCV_rf_reg2 = rf_GridSearch_reg2.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# GSCV_rf_reg2_mse = mean_squared_error(y_test, ytestHat_GSCV_rf_reg2)  # MSE
# GSCV_rf_reg2_rmse = np.sqrt(GSCV_rf_reg2_mse)  # Square root of MSE
# GSCV_rf_reg2_r2 = r2_score(y_test, ytestHat_GSCV_rf_reg2)  # R^2
# print(datetime.datetime.now()) 



# # RANDOMIZED SEARCH CV REGULARIZATION 1
# print('\n-- Regularizing Randomized Search CV Random Forest --')

# # RSCV RANDOM FOREST REGULARIZATION MODEL 1
# # Create copy
# rf_reg1_RandSearch_best_params = rf_RandSearch.best_params_

# # Change tree depth
# rf_reg1_RandSearch_best_params['max_depth'] = 10  # Regularized from 15

# # Print updated, regularized parameters
# print("Regularized 1 RSCV Random Forest Parameters", rf_reg1_RandSearch_best_params)

# # Create new RSCV model with regularized parameters
# rf_RandSearch_reg1 = RandomForestRegressor(**rf_reg1_RandSearch_best_params)

# # Print all parameters
# print("Regularized 1 RSCV Random Forest Model (all) Parameters", rf_RandSearch_reg1.get_params())

# # Fit to training data
# rf_RandSearch_reg1.fit(X_train, y_train)

# # Run predictions
# ytestHat_rscv_rf_reg1 = rf_RandSearch_reg1.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# rscv_rf_reg1_mse = mean_squared_error(y_test, ytestHat_rscv_rf_reg1)  # MSE
# rscv_rf_reg1_rmse = np.sqrt(rscv_rf_reg1_mse)  # Square root of MSE
# rscv_rf_reg1_r2 = r2_score(y_test, ytestHat_rscv_rf_reg1)  # R^2
# print(datetime.datetime.now()) 


# # RSCV RANDOM FOREST REGULARIZATION MODEL 2
# # Create copy
# rf_reg2_RandSearch_best_params = rf_RandSearch.best_params_

# # Change min_samples_leaf
# rf_reg2_RandSearch_best_params['min_samples_leaf'] = 3  # Regularized from 2

# # Print updated, regularized parameters
# print("Regularized 2 RSCV Random Forest Parameters", rf_reg2_RandSearch_best_params)

# # Create new RSCV model with regularized parameters
# rf_RandSearch_reg2 = RandomForestRegressor(**rf_reg2_RandSearch_best_params)

# # Print all parameters
# print("Regularized 2 RSCV Random Forest Model (all) Parameters", rf_RandSearch_reg2.get_params())

# # Fit to training data
# rf_RandSearch_reg2.fit(X_train, y_train)

# # Run predictions
# ytestHat_rscv_rf_reg2 = rf_RandSearch_reg2.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# rscv_rf_reg2_mse = mean_squared_error(y_test, ytestHat_rscv_rf_reg2)  # MSE
# rscv_rf_reg2_rmse = np.sqrt(rscv_rf_reg2_mse)  # Square root of MSE
# rscv_rf_reg2_r2 = r2_score(y_test, ytestHat_rscv_rf_reg2)  # R^2
# print(datetime.datetime.now()) 



# -------------------------



# # -- GRADIENT BOOSTING --
# print('\n-- Gradient Boosting Regression Model --')

# # Create the Gradient Boosting Regressor
# gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# # Fit the model
# gb_model.fit(X_train, y_train)
# print("Gradient Boosting Regressor trained and fitted (n_estimators=100, learning_rate=0.1, max_depth=3)")

# # Prediction
# y_pred_gb = gb_model.predict(X_test)

# # Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# gb_mse = mean_squared_error(y_test, y_pred_gb)
# gb_rmse = np.sqrt(gb_mse)
# gb_r2 = r2_score(y_test, y_pred_gb)



# # -- OPTIMIZING GRADIENT BOOSTING --

# # GRID SEARCH CROSS VALIDATION OPTIMIZATION
# print('\n-- Grid SearchCV Optimization for Gradient Boosting --')

# # Create the optimizing Gradient Boosting Regression model
# gscv_gb_model = GradientBoostingRegressor()

# # Define the parameter grid to search
# gb_hyperParameterGrid = {  # Will run through every combination of these parameters
#     'n_estimators': [25, 50, 100],
#     'max_depth': [None, 5, 10, 20],  # depth of trees
#     'min_samples_split': [2, 3, 4],  # how many samples to split at a node
#     'min_samples_leaf': [2, 3, 5]  # how many samples
# }

# # Perform GridSearchCV - create and fit
# gb_GridSearch = GridSearchCV(estimator = gscv_gb_model, param_grid = gb_hyperParameterGrid, cv = 5)  # CV splits data set: training on 4, testing on 5th group
# gb_GridSearch.fit(X_train, y_train)
# print("GridSearchCV Gradient Boosting created and fitted")
# print(datetime.datetime.now())

# # Print the best parameters found
# print("\nBest Grid SearchCV Gradient Boosting parameters found: ", gb_GridSearch.best_params_)
# print(datetime.datetime.now())

# # Run predictions
# tuned_gb_GSCV = gb_GridSearch.best_estimator_
# ytestHat_gb_GSCV = tuned_gb_GSCV.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# GSCV_gb_mse = mean_squared_error(y_test, ytestHat_gb_GSCV)  # MSE
# GSCV_gb_rmse = np.sqrt(GSCV_gb_mse)  # Square root of MSE
# GSCV_gb_r2 = r2_score(y_test, ytestHat_gb_GSCV)  # R^2


# # RANDOMIZED SEARCH CROSS VALIDATION TECHNIQUE OPTIMIZATION
# print('\n-- Randomized SearchCV Optimization for Gradient Boosting --')

# # Create the optimizing Gradient Boosting Regression model
# rscv_gb_model = GradientBoostingRegressor()

# # Define the parameter grid to search
# gb_hyperParameterDistributions = {
#     'n_estimators': [25, 50, 75],
#     'max_depth': [5, 10, 15],  # depth of trees
#     'min_samples_split': [2, 3, 4],  # how many samples to split at a node
#     'min_samples_leaf': [2, 3, 4]  # how many samples
# }

# # Perform Randomized Search CV - create and fit
# gb_RandSearch = RandomizedSearchCV(estimator = rscv_gb_model, param_distributions = gb_hyperParameterDistributions, n_iter= 10, cv = 5)  # n_iter -> only looks at combinations of the hyperParameters
# gb_RandSearch.fit(X_train, y_train)
# print("RandomizedSearchCV Gradient Boosting created and fitted")
# print(datetime.datetime.now())

# # Print the best parameters found
# print("\nBest Randomized SearchCV Graident Boosting parameters found: ", gb_RandSearch.best_params_)
# print(datetime.datetime.now())

# # Run predictions
# tuned_gb_rscv = gb_RandSearch.best_estimator_
# ytestHat_gb_rscv = tuned_gb_rscv.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# rscv_gb_mse = mean_squared_error(y_test, ytestHat_gb_rscv)  # MSE
# rscv_gb_rmse = np.sqrt(rscv_gb_mse)  # Square root of MSE
# rscv_gb_r2 = r2_score(y_test, ytestHat_gb_rscv)  # R^2



# # -- REGULARIZING GRADIENT BOOSTING MODEL --

# # GRID SEARCHCV GRADIENT BOOSTING REGULARIZATION 1
# print('\n-- Regularizing Grid SearchCV Gradient Boosting --')

# # GSCV GRADIENT BOOSTING REGULARIZATION MODEL 1
# # Create copy
# GSCV_gb_reg1_best_params = gb_GridSearch.best_params_

# # Change tree depth
# GSCV_gb_reg1_best_params['max_depth'] = 4  # Regularized from max_depth: 5

# # Print updated, regularized parameters
# print("Regularized 1 GSCV Gradient Boosting Parameters", GSCV_gb_reg1_best_params)

# # Create new GSCV model with regularized parameters
# gb_GridSearch_reg1 = RandomForestRegressor(**GSCV_gb_reg1_best_params)

# # Print all parameters
# print("Regularized 1 GCSV Gradient Boosting Model (all) Parameters", gb_GridSearch_reg1.get_params())

# # Fit to training data
# gb_GridSearch_reg1.fit(X_train, y_train)

# # Run predictions
# ytestHat_GSCV_gb_reg1 = gb_GridSearch_reg1.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# GSCV_gb_reg1_mse = mean_squared_error(y_test, ytestHat_GSCV_gb_reg1)  # MSE
# GSCV_gb_reg1_rmse = np.sqrt(GSCV_gb_reg1_mse)  # Square root of MSE
# GSCV_gb_reg1_r2 = r2_score(y_test, ytestHat_GSCV_gb_reg1)  # R^2
# print(datetime.datetime.now()) 


# # GSCV GRADIENT BOOSTING REGULARIZATION MODEL 2
# # Create copy
# GSCV_gb_reg2_best_params = gb_GridSearch.best_params_

# # Change min_samples_leaf
# GSCV_gb_reg2_best_params['min_samples_leaf'] = 6  # Regularized from min_samples_leaf: 5

# # Print updated, regularized parameters
# print("Regularized 2 GSCV Gradient Boosting Parameters", GSCV_gb_reg2_best_params)

# # Create new GSCV model with regularized parameters
# gb_GridSearch_reg2 = RandomForestRegressor(**GSCV_gb_reg2_best_params)

# # Print all parameters
# print("Regularized 2 GCSV Gradient Boosting Model (all) Parameters", gb_GridSearch_reg2.get_params())

# # Fit to training data
# gb_GridSearch_reg2.fit(X_train, y_train)

# # Run predictions
# ytestHat_GSCV_gb_reg2 = gb_GridSearch_reg2.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# GSCV_gb_reg2_mse = mean_squared_error(y_test, ytestHat_GSCV_gb_reg2)  # MSE
# GSCV_gb_reg2_rmse = np.sqrt(GSCV_gb_reg2_mse)  # Square root of MSE
# GSCV_gb_reg2_r2 = r2_score(y_test, ytestHat_GSCV_gb_reg2)  # R^2
# print(datetime.datetime.now()) 


# # RANDOMIZED SEARCH CV GRADIENT BOOSTING REGULARIZATION 1
# print('\n-- Regularizing Randomized Search CV Gradient Boosting --')

# # Print optimized best parameters
# print("Optimized Randomized Search CV Gradient Boosting Best Parameters: ", gb_RandSearch.best_params_)

# # RSCV GRADIENT BOOSTING REGULARIZATION MODEL 1
# # Create copy
# gb_reg1_RandSearch_best_params = gb_RandSearch.best_params_

# # Change tree depth
# gb_reg1_RandSearch_best_params['max_depth'] = 4  # Regularized from 5

# # Print updated, regularized parameters
# print("Regularized 1 RSCV Gradient Boosting Parameters", gb_reg1_RandSearch_best_params)

# # Create new RSCV model with regularized parameters
# gb_RandSearch_reg1 = GradientBoostingRegressor(**gb_reg1_RandSearch_best_params)

# # Print all parameters
# print("Regularized 1 RSCV Gradient Boosting Model (all) Parameters", gb_RandSearch_reg1.get_params())

# # Fit to training data
# gb_RandSearch_reg1.fit(X_train, y_train)

# # Run predictions
# ytestHat_rscv_gb_reg1 = gb_RandSearch_reg1.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# rscv_gb_reg1_mse = mean_squared_error(y_test, ytestHat_rscv_gb_reg1)  # MSE
# rscv_gb_reg1_rmse = np.sqrt(rscv_gb_reg1_mse)  # Square root of MSE
# rscv_gb_reg1_r2 = r2_score(y_test, ytestHat_rscv_gb_reg1)  # R^2
# print(datetime.datetime.now()) 


# # RSCV GRADIENT BOOSTING REGULARIZATION MODEL 2
# # Create copy
# gb_reg2_RandSearch_best_params = gb_RandSearch.best_params_

# # Change min_samples_leaf
# gb_reg2_RandSearch_best_params['min_samples_leaf'] = 3  # Regularized from 2

# # Print updated, regularized parameters
# print("Regularized 2 RSCV Gradient Boosting Parameters", gb_reg2_RandSearch_best_params)

# # Create new RSCV model with regularized parameters
# gb_RandSearch_reg2 = GradientBoostingRegressor(**gb_reg2_RandSearch_best_params)

# # Print all parameters
# print("Regularized 2 RSCV Gradient Boosting Model (all) Parameters", gb_RandSearch_reg2.get_params())

# # Fit to training data
# gb_RandSearch_reg2.fit(X_train, y_train)

# # Run predictions
# ytestHat_rscv_gb_reg2 = gb_RandSearch_reg2.predict(X_test)  # y test hat = predicted output values

# # Score Evaluation Metrics: Root Mean Squared Error (RMSE) & R-squared (R2)
# rscv_gb_reg2_mse = mean_squared_error(y_test, ytestHat_rscv_gb_reg2)  # MSE
# rscv_gb_reg2_rmse = np.sqrt(rscv_gb_reg2_mse)  # Square root of MSE
# rscv_gb_reg2_r2 = r2_score(y_test, ytestHat_rscv_gb_reg2)  # R^2
# print(datetime.datetime.now()) 



# -----------------------

# See feature importances for Randomized SearchCV Random Forest
feature_importances = tuned_rf_rscv.feature_importances_

feature_importance_df = pd.DataFrame({
    'feature': X_train.columns,
    'importance': feature_importances
})

top_features = feature_importance_df.sort_values(by='importance', ascending=False)

top_3_features = top_features.head(10)  
print("Top 3 Features by Importance:")
print(top_3_features)

top_features.plot(kind='bar', x='feature', y='importance', title='Feature Importance')
plt.show()


# Compute Shapley values
explainer = shap.Explainer(tuned_rf_rscv, X_train)

shap_values = explainer(X_test)

shap.summary_plot(shap_values, X_test)
shap.summary_plot(shap_values, X_test, plot_type="bar", feature_names=X_test.columns)


# -----------------------

# # -- EVALUATION METRICS
print("\n-- Evaluation metrics: --")

print(f"Random Forest metrics before optimization: RMSE={rf_rmse:.2f}, R2={rf_r2:.4f}")

# print(f"\nGrid Search CV Random Forest: RMSE={GSCV_rmse:.2f}, R2={GSCV_r2:.4f}")
# print(f"Grid SearchCV Random Forest Regularization 1: RMSE={GSCV_rf_reg1_rmse:.2f}, R2={GSCV_rf_reg1_r2:.4f}")
# print(f"Grid SearchCV Random Forest Regularization 2: RMSE={GSCV_rf_reg2_rmse:.2f}, R2={GSCV_rf_reg2_r2:.4f}")

print(f"\nRandomized Search CV Random Forest: RMSE={rscv_rmse:.2f}, R2={rscv_r2:.4f}")
# print(f"Randomized Search CV Random Forest Regularization 1: RMSE={rscv_rf_reg1_rmse:.2f}, R2={rscv_rf_reg1_r2:.4f}")
# print(f"Randomized Search CV Random Forest Regularization 2: RMSE={rscv_rf_reg2_rmse:.2f}, R2={rscv_rf_reg2_r2:.4f}")


# print(f"\nGradient Boosting metrics before optimization: RMSE={gb_rmse:.2f}, R2={gb_r2:.4f}")

# print(f"\nGrid Search CV Gradient Boosting: RMSE={GSCV_gb_rmse:.2f}, R2={GSCV_gb_r2:.4f}")
# print(f"Grid SearchCV Gradient Boosting Regularization 1: RMSE={GSCV_gb_reg1_rmse:.2f}, R2={GSCV_gb_reg1_r2:.4f}")
# print(f"Grid SearchCV Gradient Boosting Regularization 2: RMSE={GSCV_gb_reg2_rmse:.2f}, R2={GSCV_gb_reg2_r2:.4f}")

# print(f"\nRandomized Search CV Gradient Boosting: RMSE={rscv_gb_rmse:.2f}, R2={rscv_gb_r2:.4f}")
# print(f"Randomized Search CV Gradient Boosting Regularization 1: RMSE={rscv_gb_reg1_rmse:.2f}, R2={rscv_gb_reg1_r2:.4f}")
# print(f"Randomized Search CV Gradient Boosting Regularization 2: RMSE={rscv_gb_reg2_rmse:.2f}, R2={rscv_gb_reg2_r2:.4f}")

print(datetime.datetime.now()) 