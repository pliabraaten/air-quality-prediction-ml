# # Import Libraries
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import datetime
# from math import ceil
# from itertools import zip_longest
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.linear_model import LinearRegression, Ridge, Lasso
# from sklearn.metrics import mean_squared_error, r2_score
# from sklearn.impute import SimpleImputer
# from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# # Start Time
# print("Process started...")
# print(datetime.datetime.now())


# # Load the Dataset
# df = pd.read_csv("DQN1 Dataset.csv")


# # -- Initial Data Inspection --
# print("--- Original Dataset Loaded ---")
# print(f"Shape: {df.shape}")

# print("\nFirst 5 rows:")
# print(df.head())

# print("\nLast 5 rows:")
# print(df.tail())

# # Find unique indentifiers per row
# print([col for col in df.columns if df[col].nunique() == len(df)])  # checks if the number of unique values in the column is equal to the total number of rows
#     # ['sunriseEpoch', 'sunsetEpoch']

# print("\nColumns List:")
# print(df.columns)


# # -- Exploratory Data Analysis (EDA) --
# print(datetime.datetime.now())
# print("\n\n--- 1. Understand the Dataset (Exploratory Data Analysis - EDA) ---")
# print("\n--- Data Types: Numerical (int, float) and Categorical (object) ---")
# print(df.info())


# print("\n--- Descriptive Statistics (Numerical) ---")
# '''
# count: Number of non-null values
# mean: Average value
# std: Standard deviation
# min: Minimum value
# 25%: 1st quartile (25th percentile)
# 50%: Median (50th percentile)
# 75%: 3rd quartile (75th percentile)
# max: Maximum value
# '''
# print(df.describe().T)


# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# print("\n--- Descriptive Statistics (Categorical) ---")
# '''
# count: Number of non-null entries.
# unique: Number of unique values.
# top: Most frequent value.
# freq: Frequency of the most frequent value.
# '''
# print(df.describe(include=['object']).T)


# # Visualize Histogram: Distribution of Health Risk Score
# # The histogram plot shows the distribution of a numeric variable by dividing the data into intervals (called bins) and counting how many values fall into each bin.
# # Detects skewness, outliers, or multiple modes (peaks).
# plt.figure(figsize=(10, 6))
# sns.histplot(df['healthRiskScore'], kde=True)
# plt.title('Distribution of Health Risk Score')
# plt.xlabel('Health Risk Score')
# plt.ylabel('Frequency')
# plt.show()


# # Visualize Box plot: Box plot of Health Risk Score to identify potential outliers
# # The box plot displays the distribution, central value, and variability of a dataset.
# # Shows Spread of the data, Skewness (symmetry or asymmetry), Outliers, Median and range at a glance.
# plt.figure(figsize=(10, 6))
# sns.boxplot(x=df['healthRiskScore'])
# plt.title('Box Plot of Health Risk Score')
# plt.show()


# # Visualize Scatter Plot: co2 vs Health Risk Score
# # The scatter plot displays individual data points on a two-dimensional axis to show the relationship between two numeric variables.
# # Can reveal patterns, trends, clusters, or outliers.
# # Often used to explore correlation (positive, negative, or none).
# plt.figure(figsize=(10, 6))
# sns.scatterplot(x='co2', y='healthRiskScore', data=df)
# plt.title('CO2 vs. Health Risk Score')
# plt.xlabel('CO2')
# plt.ylabel('Health Risk Score')
# plt.show()


# # histogram for all these numerical features.
# print("\nHistogram for all these numerical features:")
# df.select_dtypes("number").hist(bins=20, figsize=(12, 24), edgecolor="black", layout=(10, 4))
# plt.subplots_adjust(hspace=0.8, wspace=0.8)
# plt.show()


# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# # 1.2. BarPlot to see categories count for each feature
# # Plotting this information allows us to answer: Is there few or many/rare categories for a given features?
# print("\nBarPlot to see categories count for each feature:")
# n_string_features = df.select_dtypes(object).shape[1]
# nrows, ncols = ceil(n_string_features / 4), 4
# fig, axs = plt.subplots(ncols=ncols, nrows=nrows, figsize=(14, 80))

# for feature_name, ax in zip_longest(df.select_dtypes(object), axs.ravel()):
#     if feature_name is None:
#         # do not show the axis
#         ax.axis("off")
#         continue

#     df.select_dtypes(object)[feature_name].value_counts().plot.barh(ax=ax)
#     ax.set_title(feature_name)

# plt.subplots_adjust(hspace=0.2, wspace=0.8)


# # 1.3. Check for data inconsistency (example: temperature)
# # tempmax should be >= tempmin
# inconsistent_tempmax = df[df['Temp Max'] < df['Temp Min']].shape[0]
# print(f"Number of rows where Temp Max < Temp Min: {inconsistent_tempmax}")

# # # remove the record related to: Number of rows where Year Remod/Add < Year Built: 1
# # print(f"\nRemove the record where: Year Remod/Add < Year Built: So No inconsistency")
# # df = df[df['Year Remod/Add'] >= df['Year Built']] # drop

# inconsistent_remod_year = df[df['Year Remod/Add'] < df['Year Built']].shape[0]
# inconsistent_sold_year_built = df[df['Yr Sold'] < df['Year Built']].shape[0]
# print(f"Number of rows where Year Remod/Add < Year Built: {inconsistent_remod_year}")
# print(f"Number of rows where Yr Sold < Year Built: {inconsistent_sold_year_built}")


# --- 2. Handle Missing Values ---
# print(datetime.datetime.now())
# print("\n\n--- 2. Handle Missing Values ---")
# missing_values = df.isnull().sum().sort_values(ascending=False)
# missing_percent = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
# missing_data_summary = pd.DataFrame({'Missing Count': missing_values, 'Missing Percent': missing_percent})
# print("\nMissing Values Summary (Top 20):")
# print(missing_data_summary[missing_data_summary['Missing Count'] > 0].head(20))


# # 2.1. Column deletion: Remove columns with a high percentage of missing values
# print(f"The shape before dropping high-missing columns: {df.shape}")

# # Threshold: Let's say > 16% missing values
# threshold_missing_cols = 0.16 * len(df)
# cols_to_drop_missing = missing_data_summary[missing_data_summary['Missing Count'] > threshold_missing_cols].index.tolist()
# '''
# # Common high-missing columns often include 'Alley', 'Pool QC', 'Fence', 'Misc Feature', 'Fireplace Qu'
# # Let's refine this list slightly based on common knowledge and the output
# # 'Fireplace Qu' might be salvageable or mean "No Fireplace". The problem statement is generic, so we follow it.
# # For this script, we'll stick to the defined threshold.
# '''
# df.drop(columns=cols_to_drop_missing, inplace=True) # drop 7 columns
# print(f"Dropped columns with > 16% missing values: {cols_to_drop_missing}")
# print(f"New shape after dropping high-missing columns: {df.shape}\n")


# # 2.2. Reduce multicollinearity: Remove columns with a high correlation
# # HeatMap: visualizes the correlations between numerical features in Dataset, and reduce multicollinearity before modeling.
# # Multicollinearity refers to a situation in regression analysis where two or more independent variables are highly correlated with each other.
# # This means they contain similar information about the variance in the target variable, so both are not needed
# print(f"The shape before reducing multicollinearity: {df.shape}")
# correlation_matrix = df.corr(numeric_only=True)
# plt.figure(figsize=(20,12))
# sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
# plt.show() 

# # df.drop(columns=['Garage Area'], inplace=True) # GrageArea and GarageCars are highly correlated with 89%. Drop GarageArea.
# print(f"The shape after reducing multicollinearity: {df.shape}")

# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# # Identify numerical columns after dropping some columns
# numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
# numerical_cols

# # Identify categorical columns after dropping some columns
# categorical_cols = df.select_dtypes(include='object').columns.tolist()
# categorical_cols


# # 2.3. Remove target from numerical_cols from list (not dataset here)
# if 'healthRiskScore' in numerical_cols: numerical_cols.remove('healthRiskScore')
# #if 'Order' in numerical_cols: numerical_cols.remove('Order') # Row data 
# #if 'PID' in numerical_cols: numerical_cols.remove('PID') # Will be dropped later anyway - Row data 
# numerical_cols

# # Null Values: See numerical column "Garage Yr Blt' with null values; this will be fixed in the next line
# df[df['Garage Yr Blt'].isnull()].head(5)


# # 2.4. Impute for numerical columns that are null: Impute with mean for each numerical columns:
# # The mean is the avarage value of the column
# print("Top 5 Missing values in the Dataset (both numerical and categorical):")
# print(pd.DataFrame({'Missing_Count': df.isnull().sum(), 'Data_Type': df.dtypes}).sort_values(by='Missing_Count', ascending=False).head())

# print("\nDo numerical imputation:")
# # For numerical columns: Impute with mean
# for col in numerical_cols:
#     if df[col].isnull().any(): # Optional: Check if the column actually has missing values to be slightly more efficient
#         mean_value = df[col].mean()
#         df[col].fillna(mean_value, inplace=True)

# # Let's check for remaining NaNs to ensure the numerical imputation worked; No numeric type so numeric imputation worked
# print("\nTop 5 Missing values in the Dataset (both numerical and categorical) after numerical imputation (should be no numeric types):")
# print(pd.DataFrame({'Missing_Count': df.isnull().sum(), 'Data_Type': df.dtypes}).sort_values(by='Missing_Count', ascending=False).head())

# # See numerical columns "Garage Yr Blt' with null values imputed; not null anymore
# df[df['Garage Yr Blt'].isnull()].head(5)

# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# # Null Values: See categorical column "Garage Type' with null values; this will be fixed in the next line
# df[df['Garage Type'].isnull()].head(5)


# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# # 2.5. Impute for categorical columns: Impute with mode for each categorical columns:
# # The mode is the value that appears most frequently in that column.
# # df[col].mode()[0] is because a column can have multiple modes (i.e., several values that appear with the same highest frequency).
# print("Top 5 Missing values in the Dataset (both numerical and categorical):")
# print(pd.DataFrame({'Missing_Count': df.isnull().sum(), 'Data_Type': df.dtypes}).sort_values(by='Missing_Count', ascending=False).head())

# print("\nDo Dataset imputation for categorical columns only (numerical will be handled by pipeline):")
# for col in categorical_cols:
#     df[col].fillna(df[col].mode()[0], inplace=True) # df[col].mode()[0] => highest frequency; The fillna() method in pandas is specifically designed to fill only the missing values in a DataFrame.

# # Let's check for remaining NaNs to ensure the categorical imputation worked; No Obeject type so categorical imputation worked
# print("\nTop 5 Missing values in the Dataset (both numerical and categorical) after categorical imputation (should be no object, no numeric types now, numerical will be handled by pipeline):")
# print(pd.DataFrame({'Missing_Count': df.isnull().sum(), 'Data_Type': df.dtypes}).sort_values(by='Missing_Count', ascending=False).head())

# # See categorical column "Garage Type' with null values imputed; not null anymore
# df[df['Garage Type'].isnull()].head(5)


# # --- 3. Address Duplicate and Irrelevant Data ---
# print(datetime.datetime.now())
# print("\n\n--- 3. Address Duplicate and Irrelevant Data ---")
# print(f"Shape before dropping duplicates: {df.shape}")


# # 3.1. Duplicate removal
# num_duplicates_before = df.duplicated().sum()
# df.drop_duplicates(inplace=True) # drop
# num_duplicates_after = df.duplicated().sum()
# print(f"Number of duplicate rows found and removed: {num_duplicates_before}")
# print(f"Shape after dropping duplicates: {df.shape}")


# # 3.2. Irrelevant columns removal; 'Order', 'PID'
# print(f"Shape before dropping irrelevant columns: {df.shape}")
# irrelevant_cols = ['Order', 'PID']
# df.drop(columns=irrelevant_cols, inplace=True) # drop

# print(f"Dropped irrelevant columns in Dataset: {irrelevant_cols}")
# print(f"Shape after dropping irrelevant columns: {df.shape}")


# # --- 4. Handle Outliers ---
# print(datetime.datetime.now())
# print("\n\n--- 4. Handle Outliers ---")
# # Focus on 'Gr Liv Area' and 'SalePrice' as examples. The same steps should be considered for some other columns.
# # The Z-score, also known as the standard score, tells us how many standard deviations above or blow the mean
# # Z-score = (the data point - mean of the dataset)/standard deviation of the dataset
# # Using Z-score for outlier detection. Threshold of 3 (standard deviations above the mean). Values with Z-scores above 3 or below -3 are often considered outliers.
# # std()= standard deviation of the dataset. Standard deviation is a measure of how spread out the numbers in a dataset are around the mean (average).
# # Make columns have mean of 0, standard deviation of 1 (z-score)
# print(f"Shape before removing 'Gr Liv Area' outliers rows: {df.shape}")

# # Visualize Scatter Plot: Gr Liv Area vs SalePrice
# plt.figure(figsize=(10, 6))
# sns.scatterplot(x='Gr Liv Area', y='SalePrice', data=df)
# plt.title('Gr Liv Area vs. SalePrice (before Outlier Removal)')
# plt.xlabel('Gr Liv Area')
# plt.ylabel('SalePrice')
# plt.show()


# # 4.1. Outlier detection for 'Gr Liv Area'
# z_scores_grlivarea = np.abs((df['Gr Liv Area'] - df['Gr Liv Area'].mean()) / df['Gr Liv Area'].std())
# outliers_grlivarea = df[z_scores_grlivarea > 3]

# print(f"\nNumber of outliers detected in 'Gr Liv Area' using Z-score > 3: {len(outliers_grlivarea)}")

# # Removal
# df = df[z_scores_grlivarea <= 3] # Keeps only z_scores_grlivarea <= 3; so outliers dropped
# print(f"Shape after removing 'Gr Liv Area' outliers rows: {df.shape}")

# # Visualize Scatter Plot: Gr Liv Area vs SalePrice
# plt.figure(figsize=(10, 6))
# sns.scatterplot(x='Gr Liv Area', y='SalePrice', data=df)
# plt.title('Gr Liv Area vs. SalePrice (after Outlier Removal)')
# plt.xlabel('Gr Liv Area')
# plt.ylabel('SalePrice')
# plt.show()


# # 4.2. Outlier detection for 'SalePrice' (Target Variable)
# # It's generally better to transform the target or use robust models, it this case we are demonstrating removal.
# print(f"Shape before removing 'SalePrice' outliers rows: {df.shape}")

# # Re-visualize SalePrice
# plt.figure(figsize=(10, 6))
# sns.histplot(df['SalePrice'], kde=True)
# plt.title('Distribution of SalePrice (before Outlier Removal)')
# plt.show()

# # Outlier detection for 'SalePrice'
# z_scores_saleprice = np.abs((df['SalePrice'] - df['SalePrice'].mean()) / df['SalePrice'].std())
# outliers_saleprice = df[z_scores_saleprice > 3]
# print(f"\nNumber of outliers detected in '{'SalePrice'}' using Z-score > 3: {len(outliers_saleprice)}")

# # Removal
# df = df[z_scores_saleprice <= 3] # Keeps only z_scores_grlivarea <= 3; so outliers dropped
# print(f"Shape after removing 'SalePrice' outliers rows: {df.shape}")

# # Re-visualize SalePrice
# plt.figure(figsize=(10, 6))
# sns.histplot(df['SalePrice'], kde=True)
# plt.title('Distribution of SalePrice (After Outlier Removal)')
# plt.show()


# # --- 5. Feature Engineering ---
# print(datetime.datetime.now())
# print("\n\n--- 5. Feature Engineering ---")
# print(f"Shape before Feature Engineering: {df.shape}")


# # 5.1 Create Create New Column to Replace Columns: HouseAge = 'Yr Sold' - 'Year Built'
# df['HouseAge'] = df['Yr Sold'] - df['Year Built']
# print("Created 'HouseAge' feature in dataset")
# df.drop(['Yr Sold', 'Year Built'], axis=1, inplace=True) # Remove 'Yr Sold' and 'Year Built' to avoid multicollinearity for Linear Regression
# print("Removed 'Yr Sold' and 'Year Built' from dataset")
# '''
# Linear models (like Linear Regression, Logistic Regression), having 'HouseAge', 'Yr Sold', and 'Year Built' together can introduce multicollinearity. So best to remove 'Yr Sold', 'Year Built'
# Tree-based models (like Random Forest, XGBoost) donâ€™t assume linear relationships, and are not sensitive to multicollinearity. No need to remove 'Yr Sold', 'Year Built'
# '''
# # 5.2. Create TotalSF = 'Total Bsmt SF', '1st Flr SF', '2nd Flr SF'
# df['TotalSF'] = df['Total Bsmt SF'] + df['1st Flr SF'] + df['2nd Flr SF']
# print("Created 'TotalSF' feature in dataset")

# print(f"Shape after Feature Engineering: {df.shape}")


# # 5.3. Refresh numerical and categorical column lists as feature engineering might change types or add columns
# numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
# if 'SalePrice' in numerical_cols: numerical_cols.remove('SalePrice') # Ensure target is not a feature
# categorical_cols = df.select_dtypes(include='object').columns.tolist()

# print(f"\nNumerical columns for processing: {numerical_cols}")
# print(f"Categorical columns for processing: {categorical_cols}")

# df.head()


# # 5.4. Impute missing numerical values: SimpleImputer() is  used to fill in (impute) missing values in your dataset.
# num_imputer = SimpleImputer(strategy='mean') # mean is used
# df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols]) # Handles any remaining numericals (should be none as done before)


# # 5.5. Standardization: Standardizes numerical features; StandardScaler() standardizes numerical features by removing the mean and scaling to unit variance
# # Standardization: Make columns have mean of 0, standard deviation of 1 (z-score)
# scaler = StandardScaler()
# df[numerical_cols] = scaler.fit_transform(df[numerical_cols]) # SalePrice is not in numerical_cols, so not standardized.


# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# # 5.6. Impute missing categorical values: SimpleImputer() is  used to fill in (impute) missing values in your dataset.
# cat_imputer = SimpleImputer(strategy='most_frequent') # most_frequent is used
# df[categorical_cols]  = cat_imputer.fit_transform(df[categorical_cols]) # Handles any remaining categoricals (should be none as done before)


# # ONLY NEEDED IF CATEGORICAL DATA IS INCLUDED ##
# # 5.7. OneHotEncoder: One-hot encoding is a method to convert categorical variables into a numerical format that machine learning models can understand.
# '''
# OneHotEncoder: Transform options (like 'red', 'green', 'blue') in a Color categorical column options into columns (like 'red', 'green', 'blue') in a format like this:
# Color	->	red	green	blue
# red	->	1	0	0
# green	->	0	1	0
# blue	->	0	0	1
# '''
# print(f"Shape before OneHotEncoder: {df.shape}")
# encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
# cat_encoded = encoder.fit_transform(df[categorical_cols])

# # Create a DataFrame with proper column names and same index
# encoded_cols = encoder.get_feature_names_out(categorical_cols)
# cat_encoded_df = pd.DataFrame(cat_encoded, columns=encoded_cols, index=df.index)

# # Drop the original categorical columns
# df = df.drop(columns=categorical_cols)

# # Concatenate the original DataFrame with the new one-hot encoded DataFrame
# df = pd.concat([df, cat_encoded_df], axis=1)
# print(f"Shape after OneHotEncoder: {df.shape}")

# df.head()


# # --- 6. Split Data into Training and Testing Sets ---
# print(datetime.datetime.now())
# print("\n\n--- 6. Split Data into Training and Testing Sets ---")
# X = df.drop('healthRiskScore', axis=1)
# y = df['healthRiskScore']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 20% test, 80% training
# print(f"Training set shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
# print(f"Testing set shape: X_test: {X_test.shape}, y_test: {y_test.shape}")


# # --- 7. Fit the models ---
# print(datetime.datetime.now())
# print("\n\n--- 7. Fit the model - Training the Linear Regression model ---")

# # Create the model
# lr_model = LinearRegression()

# # Fit the model
# lr_model.fit(X_train, y_train)


# # --- 8. Make Predictions - Linear Regression ---
# print(datetime.datetime.now())
# print("\n\n--- 8. Make Predictions - Linear Regression ---")

# # Linear Regression is a statistical method that attempts to model the relationship between
# # a dependent variable and one or more independent variables by fitting a linear equation
# # to the observed data. It aims to find the best-fitting straight line through the points.
# '''
# Mean Squared Error (MSE): The average of the squared differences between the predicted and actual values. It shows how much your predictions deviate from the true values, with larger errors penalized more. Lower is better.
# Root Mean Squared Error (RMSE): The square root of MSE, giving error in the original units of the target variable. Itâ€™s easier to interpret than MSE because itâ€™s in the same scale as your data.
# R-squared (R2): Represents the proportion of variance in the target variable explained by the model. It ranges from 0 to 1 (or less than 0 if model is bad). Closer to 1 means better fit.
# '''
# # Initialize list to store model metrics for comparison
# model_comparison_data = []


# # 8.1. Make predictions
# y_pred = lr_model.predict(X_test)


# # 8.2. Evaluate the model
# lr_mse = mean_squared_error(y_test, y_pred)
# lr_rmse = np.sqrt(lr_mse)
# lr_r2 = r2_score(y_test, y_pred)

# model_comparison_data.append({'Model': 'Linear Regression Metrics', 'MSE': lr_mse, 'RMSE': lr_rmse, 'R2 Score': lr_r2})
# print(f"Linear Regression Metrics: MSE={lr_mse:.2f}, RMSE={lr_rmse:.2f}, R2={lr_r2:.4f}")

# # Example: 430,051,794.13 means on average, squared errors are very large.
# # Example: 20,737.69 means on average, predictions differ from actual values by about 20,738 units.
# # Example: 0.9247 means about 92.47% of the variance in the data is explained by the model, which is very good.


# # --- 9. Ridge Regression (L2 Regularization) ---
# print(datetime.datetime.now())
# print("\n\n--- 9. Ridge Regression (L2 Regularization) ---")
# # L1 (Lasso) and L2 (Ridge) regularizations
# # They are techniques used to prevent overfitting in machine learning models by adding a penalty to the loss function.
# # This penalty shrinks the coefficients of less important features towards zero
# # L1 (Lasso): some coefficients become exactly zero (effectively performing feature selection)
# # L2 (Ridge): Shrinks coefficients towards zero but rarely makes them exactly zero
# #
# # Ridge Regression is a type of linear regression that includes an L2 regularization penalty to prevent overfitting
# # This penalty shrinks the coefficients of less important features towards zero,
# # helping to prevent multicollinearity and overfitting by reducing model complexity.

# # Create the Ridge model
# # Alpha is the regularization strength. Larger values specify stronger regularization.
# ridge_model = Ridge(alpha=1.0) # Default alpha, can be tuned

# # Fit the model
# ridge_model.fit(X_train, y_train)
# print("Ridge Regression model trained (alpha=1.0).")

# # Make predictions
# y_pred_ridge = ridge_model.predict(X_test)

# # Evaluate the Ridge model
# ridge_mse = mean_squared_error(y_test, y_pred_ridge)
# ridge_rmse = np.sqrt(ridge_mse)
# ridge_r2 = r2_score(y_test, y_pred_ridge)

# model_comparison_data.append({'Model': 'Ridge Regression Metrics', 'MSE': ridge_mse, 'RMSE': ridge_rmse, 'R2 Score': ridge_r2})
# print(f"Ridge Regression Metrics: MSE={ridge_mse:.2f}, RMSE={ridge_rmse:.2f}, R2={ridge_r2:.4f}")


# # --- 10. Lasso Regression (L1 Regularization) ---
# print(datetime.datetime.now())
# print("\n\n--- 10. Lasso Regression (L1 Regularization) ---")
# # Lasso (Least Absolute Shrinkage and Selection Operator) Regression is another type of linear regression
# # that includes an L1 regularization penalty to prevent overfitting. This penalty can shrink some coefficients
# # exactly to zero, effectively performing feature selection and creating a more interpretable model.

# # Create the Lasso model
# # May need to increase max_iter if it doesn't converge with default.
# lasso_model = Lasso(alpha=1.0, max_iter=10000) # Default alpha, can be tuned

# # Fit the model
# lasso_model.fit(X_train, y_train)
# print("Lasso Regression model trained (alpha=1.0).")

# # Make predictions
# y_pred_lasso = lasso_model.predict(X_test)

# # Evaluate the Lasso model
# lasso_mse = mean_squared_error(y_test, y_pred_lasso)
# lasso_rmse = np.sqrt(lasso_mse)
# lasso_r2 = r2_score(y_test, y_pred_lasso)

# model_comparison_data.append({'Model': 'Lasso Regression Metrics', 'MSE': lasso_mse, 'RMSE': lasso_rmse, 'R2 Score': lasso_r2})
# print(f"Lasso Regression Metrics: MSE={lasso_mse:.2f}, RMSE={lasso_rmse:.2f}, R2={lasso_r2:.4f}")


# # --- 11. Random Forest Regressor (Ensemble Learning) ---
# print(datetime.datetime.now())
# print("\n\n--- 11. Random Forest Regressor (Ensemble Learning) ---")
# # Random Forest Regressor is an ensemble learning method that operates by constructing
# # a multitude of decision trees at training time and outputting the mean prediction of the individual trees.
# # It is robust to overfitting and can handle complex datasets.

# # Random Forest
# rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_estimators is the number of trees, n_jobs=-1 uses all processors
# rf_model.fit(X_train, y_train)
# print("Random Forest Regressor model trained (n_estimators=100).")

# y_pred_rf = rf_model.predict(X_test)
# rf_mse = mean_squared_error(y_test, y_pred_rf)
# rf_rmse = np.sqrt(rf_mse)
# rf_r2 = r2_score(y_test, y_pred_rf)

# model_comparison_data.append({'Model': 'Random Forest Regressor Metrics', 'MSE': rf_mse, 'RMSE': rf_rmse, 'R2 Score': rf_r2})
# print(f"Random Forest Metrics: MSE={rf_mse:.2f}, RMSE={rf_rmse:.2f}, R2={rf_r2:.4f}")


# # --- 12. Gradient Boosting Regressor (Ensemble Learning) ---
# print(datetime.datetime.now())
# print("\n\n--- 12. Gradient Boosting Regressor (Ensemble Learning) ---")
# # Gradient Boosting Regressor is an ensemble learning technique that builds models
# # (typically decision trees) sequentially. Each new model attempts to correct the errors made by the previous ones,
# # leading to a powerful and accurate predictive model.

# # Gradient Boosting
# gbr_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
# gbr_model.fit(X_train, y_train)
# print("Gradient Boosting Regressor model trained (n_estimators=100, learning_rate=0.1, max_depth=3).")

# y_pred_gbr = gbr_model.predict(X_test)
# gbr_mse = mean_squared_error(y_test, y_pred_gbr)
# gbr_rmse = np.sqrt(gbr_mse)
# gbr_r2 = r2_score(y_test, y_pred_gbr)

# model_comparison_data.append({'Model': 'Gradient Boosting Regressor Metrics', 'MSE': gbr_mse, 'RMSE': gbr_rmse, 'R2 Score': gbr_r2})
# print(f"Gradient Boosting Regressor Metrics: MSE={gbr_mse:.2f}, RMSE={gbr_rmse:.2f}, R2={gbr_r2:.4f}")


# # --- 13. Hyperparameter Tuning (Example with Ridge Regression using GridSearchCV) ---
# # Hyperparameter tuning is the process of finding the best combination of hyperparameters for a machine learning model to improve its performance.
# # This section demonstrates how to use GridSearchCV to find the optimal hyperparameter (alpha)
# # for a Ridge Regression model. GridSearchCV systematically works through multiple
# # hyperparameter combinations and evaluates them using cross-validation (CV).
# def ridgeRegressionHyperparameterTuning():
#   print(datetime.datetime.now())
#   print("\n\n--- 11. Hyperparameter Tuning (Example with Ridge Regression using GridSearchCV) ---")

#   # Define the parameter grid for Ridge's alpha
#   # Alpha values to test. np.logspace creates values evenly spaced on a log scale.
#   param_grid_ridge = {'alpha': np.logspace(-4, 2, 7)} # e.g., [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]

#   # Instantiate GridSearchCV
#   # cv=5 means 5-fold cross-validation
#   # scoring='r2' means it will try to maximize R-squared (can also use 'neg_mean_squared_error')
#   ridge_grid_search = GridSearchCV(Ridge(max_iter=10000), param_grid_ridge, cv=5, scoring='r2', verbose=1)

#   print("Starting GridSearchCV for Ridge Regression...")
#   # Fit GridSearchCV to the training data
#   ridge_grid_search.fit(X_train, y_train)

#   print("\nGridSearchCV for Ridge Finished.")
#   print(f"Best Alpha found: {ridge_grid_search.best_params_['alpha']}")
#   print(f"Best R2 score during cross-validation: {ridge_grid_search.best_score_:.4f}")

#   # Get the best Ridge model from GridSearchCV
#   best_ridge_model = ridge_grid_search.best_estimator_

#   # Make predictions with the best Ridge model
#   y_pred_best_ridge = best_ridge_model.predict(X_test)

#   # Evaluate the best Ridge model
#   best_ridge_mse = mean_squared_error(y_test, y_pred_best_ridge)
#   best_ridge_rmse = np.sqrt(best_ridge_mse)
#   best_ridge_r2 = r2_score(y_test, y_pred_best_ridge)

#   model_comparison_data.append({'Model': 'Ridge Regression Tuned Metrics', 'MSE': best_ridge_mse, 'RMSE': best_ridge_rmse, 'R2 Score': best_ridge_r2})
#   print(f"Ridge Regression Tuned Metrics: MSE={best_ridge_mse:.2f}, RMSE={best_ridge_rmse:.2f}, R2={best_ridge_r2:.4f}")

# ridgeRegressionHyperparameterTuning()


# # --- 14. Hyperparameter Tuning (Example with Lasso Regression using GridSearchCV) ---
# # This section shows hyperparameter tuning for Lasso Regression using
# # GridSearchCV to find the best 'alpha' value. This helps optimize the Lasso model's
# # balance between fitting the data and regularizing coefficients.
# def lassoRegressionHyperparameterTuning():
#   print(datetime.datetime.now())
#   print("\n\n--- 12. Hyperparameter Tuning (Example with Lasso Regression using GridSearchCV) ---")

#   # Define the parameter grid for Lasso's alpha
#   param_grid_lasso = {'alpha': np.logspace(-4, 1, 6)} # e.g., [0.0001, 0.001, 0.01, 0.1, 1, 10]

#   # Instantiate GridSearchCV
#   lasso_grid_search = GridSearchCV(Lasso(max_iter=10000), param_grid_lasso, cv=5, scoring='r2', verbose=1)

#   print("Starting GridSearchCV for Lasso Regression...")
#   # Fit GridSearchCV to the training data
#   lasso_grid_search.fit(X_train, y_train)

#   print("\nGridSearchCV for Lasso Finished.")
#   print(f"Best Alpha found: {lasso_grid_search.best_params_['alpha']}")
#   print(f"Best R2 score during cross-validation: {lasso_grid_search.best_score_:.4f}")

#   # Get the best Lasso model from GridSearchCV
#   best_lasso_model = lasso_grid_search.best_estimator_

#   # Make predictions with the best Lasso model
#   y_pred_best_lasso = best_lasso_model.predict(X_test)

#   # Evaluate the best Lasso model
#   best_lasso_mse = mean_squared_error(y_test, y_pred_best_lasso)
#   best_lasso_rmse = np.sqrt(best_lasso_mse)
#   best_lasso_r2 = r2_score(y_test, y_pred_best_lasso)

#   model_comparison_data.append({'Model': 'Lasso Regression Tuned Metrics', 'MSE': best_lasso_mse, 'RMSE': best_lasso_rmse, 'R2 Score': best_lasso_r2})
#   print(f"Lasso Regression Tuned Metrics: MSE={best_lasso_mse:.2f}, RMSE={best_lasso_rmse:.2f}, R2={best_lasso_r2:.4f}")

# lassoRegressionHyperparameterTuning()


# # --- 15. Model Comparison Summary Table ---
# print(datetime.datetime.now())
# print("\n\n--- 15. Model Comparison Summary ---")

# comparison_df = pd.DataFrame(model_comparison_data)
# comparison_df.set_index('Model', inplace=True)
# # Sort by R2 score for the table and chart
# comparison_df_sorted = comparison_df.sort_values(by='R2 Score', ascending=False)
# print(comparison_df_sorted)

# # Bar chart for R2 Scores
# plt.figure(figsize=(12, 7))
# bars = plt.bar(comparison_df_sorted.index, comparison_df_sorted['R2 Score'], color=sns.color_palette("viridis", len(comparison_df_sorted)))
# plt.xlabel("Model", fontsize=14)
# plt.ylabel("R2 Score", fontsize=14)
# plt.title("Model Comparison: R2 Scores", fontsize=16)
# plt.xticks(rotation=45, ha="right", fontsize=10) # Rotate labels for better readability
# plt.yticks(fontsize=10)
# plt.ylim(max(0, comparison_df_sorted['R2 Score'].min() - 0.05), min(1, comparison_df_sorted['R2 Score'].max() + 0.05)) # Adjust y-axis limits
# plt.grid(axis='y', linestyle='--', alpha=0.7)

# # Add R2 score values on top of each bar
# for bar in bars:
#     yval = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.005, f'{yval:.4f}', ha='center', va='bottom', fontsize=9)

# plt.tight_layout() # Adjust layout to prevent labels from overlapping
# plt.show()