# # Import Libraries
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import datetime
# from math import ceil
# from itertools import zip_longest
# from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
# from sklearn.ensemble import RandomForestClassifier
# from xgboost import XGBClassifier
# from lightgbm import LGBMClassifier
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.ensemble import VotingClassifier

# print("Process started...")
# print(datetime.datetime.now())

# # Load the dataset
# # Kaggle Ref: https://www.kaggle.com/datasets/prevek18/ames-housing-dataset
# # Kaggle Ref: The data description file: https://www.kaggle.com/code/alexisbcook/categorical-variables/data
# '''
# The "AmesHousing.csv" file is a dataset containing information on residential home sales in Ames, Iowa, USA, from 2006 to 2010
# - The dataset contains 2,930 observations (rows), each representing a single house sale.
# - It includes 82 explanatory variables (columns) describing different aspects of the houses, such as:
# - Lot size and dimensions
# - House characteristics (e.g., number of bedrooms, bathrooms, square footage, garage, fireplace).
# - Location (neighborhood)
# - Construction and remodeling dates
# - Material and finish quality
# - Overall condition and quality ratings
# - Sale type and condition
# - The target variable is "SalePrice", which is the actual sale price of the house.
# '''
# df = pd.read_csv("D682 AmesHousing.csv")

# print("--- Original Dataset Loaded ---")
# print(f"Shape: {df.shape}")

# print("\nFirst 5 rows:")
# #print(df.head())
# df.head()

# print("\nLast 5 rows:")
# df.tail()

# # what is unique identifier in dataset?
# # this condition checks if the number of unique values in the column is equal to the total number of rows.
# # If true, it means every value in that column is unique, making it a potential unique identifier.
# [col for col in df.columns if df[col].nunique() == len(df)]

# print("\nColumns List:")
# df.columns

# # --- 1. Understand the Dataset (Exploratory Data Analysis - EDA) ---
# print(datetime.datetime.now())
# print("\n\n--- 1. Understand the Dataset (Exploratory Data Analysis - EDA) ---")
# print("\n--- Data Types: Numerical (int, float) and Categorical (object) ---")
# df.info()

# print("\n--- Descriptive Statistics (Numerical) ---")
# df.describe().T

# print("\n--- Descriptive Statistics (Categorical) ---")
# df.describe(include=['object']).T

# # Visualize Histogram: Distribution of SalePrice
# # The histogram plot shows the distribution of a numeric variable by dividing the data into intervals (called bins) and counting how many values fall into each bin.
# # Detects skewness, outliers, or multiple modes (peaks).
# plt.figure(figsize=(10, 6))
# sns.histplot(df['SalePrice'], kde=True)
# plt.title('Distribution of SalePrice')
# plt.xlabel('SalePrice')
# plt.ylabel('Frequency')
# plt.show()

# # Visualize Histogram: Distribution of Gr Liv Area (Ground Living Area)
# plt.figure(figsize=(10, 6))
# sns.histplot(df['Gr Liv Area'], kde=True)
# plt.title('Distribution of Gr Liv Area')
# plt.xlabel('Gr Liv Area')
# plt.ylabel('Frequency')
# plt.show()

# # Visualize Box plot: Box plot of SalePrice to identify potential outliers
# # The box plot displays the distribution, central value, and variability of a dataset.
# # â€œMinimum=Q1-1.5*IQR", First quartile [Q1-25%], Median=interquartile range (IQR), Third quartile [Q3-75%] and â€œMaximum=Q3+1.5*IQRâ€
# # Shows Spread of the data, Skewness (symmetry or asymmetry), Outliers, Median and range at a glance.
# plt.figure(figsize=(10, 6))
# sns.boxplot(x=df['SalePrice'])
# plt.title('Box Plot of SalePrice')
# plt.show()

# # Outliers in SalePrice
# outliers_df = df[(df['SalePrice'] > 700000)]
# outliers_df

# # Visualize Box plot: Box plot of Gr Liv Area to identify potential outliers
# plt.figure(figsize=(10, 6))
# sns.boxplot(x=df['Gr Liv Area'])
# plt.title('Box Plot of Gr Liv Area')
# plt.show()

# # Outliers in SalePrice
# df[(df['Gr Liv Area'] > 5000)]

# # 1.1. drop an outlier record in the dataset with Oder=2181
# df = df[df['Order'] != 2181]
# df[(df['Gr Liv Area'] > 5000)]

# # Visualize Scatter Plot: Gr Liv Area vs SalePrice
# # The scatter plot displays individual data points on a two-dimensional axis to show the relationship between two numeric variables.
# # Can reveal patterns, trends, clusters, or outliers.
# # Often used to explore correlation (positive, negative, or none).
# plt.figure(figsize=(10, 6))
# sns.scatterplot(x='Gr Liv Area', y='SalePrice', data=df)
# plt.title('Gr Liv Area vs. SalePrice')
# plt.xlabel('Gr Liv Area')
# plt.ylabel('SalePrice')
# plt.show()

# # Visualize Scatter Plot: Year Built vs SalePrice
# plt.figure(figsize=(10, 6))
# sns.scatterplot(x='Year Built', y='SalePrice', data=df)
# plt.title('Year Built vs. SalePrice')
# plt.xlabel('Year Built')
# plt.ylabel('SalePrice')
# plt.show()

# # histogram for all these numerical features.
# print("\nHistogram for all these numerical features:")
# df.select_dtypes("number").hist(bins=20, figsize=(12, 24), edgecolor="black", layout=(10, 4))
# plt.subplots_adjust(hspace=0.8, wspace=0.8)
# plt.show()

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

# # 1.3. Check for data inconsistency (example: Years)
# # Yr Sold should be >= Year Built & Year Remod/Add should be >= Year Built
# inconsistent_remod_year = df[df['Year Remod/Add'] < df['Year Built']].shape[0]
# inconsistent_sold_year_built = df[df['Yr Sold'] < df['Year Built']].shape[0]
# print(f"Number of rows where Year Remod/Add < Year Built: {inconsistent_remod_year}")
# print(f"Number of rows where Yr Sold < Year Built: {inconsistent_sold_year_built}")

# # remove the record related to: Number of rows where Year Remod/Add < Year Built: 1
# print(f"\nRemove the record where: Year Remod/Add < Year Built: So No inconsistency")
# df = df[df['Year Remod/Add'] >= df['Year Built']]

# inconsistent_remod_year = df[df['Year Remod/Add'] < df['Year Built']].shape[0]
# inconsistent_sold_year_built = df[df['Yr Sold'] < df['Year Built']].shape[0]
# print(f"Number of rows where Year Remod/Add < Year Built: {inconsistent_remod_year}")
# print(f"Number of rows where Yr Sold < Year Built: {inconsistent_sold_year_built}")

# # --- 2. Handle Missing Values ---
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
# df.drop(columns=cols_to_drop_missing, inplace=True)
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

# df.drop(columns=['Garage Area'], inplace=True) # GrageArea and GarageCars are highly correlated with 89%. Drop GarageArea.
# print(f"The shape after reducing multicollinearity: {df.shape}")

# # Identify numerical columns after dropping some columns
# numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
# numerical_cols

# # Identify categorical columns after dropping some columns
# categorical_cols = df.select_dtypes(include='object').columns.tolist()
# categorical_cols

# # 2.3. Remove target from numerical_cols if it's there
# if 'SalePrice' in numerical_cols: numerical_cols.remove('SalePrice')
# if 'Order' in numerical_cols: numerical_cols.remove('Order') # Will be dropped later anyway
# if 'PID' in numerical_cols: numerical_cols.remove('PID') # Will be dropped later anyway
# numerical_cols

# # See numerical column "Garage Yr Blt' with null values; this will be fixed in the next line
# df[df['Garage Yr Blt'].isnull()].head(5)

# # 2.4. Impute for numerical columns: Impute with mean for each numerical columns:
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

# # See categorical column "Garage Type' with null values; this will be fixed in the next line
# df[df['Garage Type'].isnull()].head(5)

# # 2.5. Impute for categorical columns: Impute with mode for each categorical columns:
# # The mode is the value that appears most frequently in that column.
# # df[col].mode()[0] is because a column can have multiple modes (i.e., several values that appear with the same highest frequency).
# print("Top 5 Missing values in the Dataset (both numerical and categorical):")
# print(pd.DataFrame({'Missing_Count': df.isnull().sum(), 'Data_Type': df.dtypes}).sort_values(by='Missing_Count', ascending=False).head())

# print("\nDo Dataset imputation for categorical columns only (numerical will be handled by pipeline):")
# for col in categorical_cols:
#     df[col].fillna(df[col].mode()[0], inplace=True) # The fillna() method in pandas is specifically designed to fill only the missing values in a DataFrame.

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
# df.drop_duplicates(inplace=True)
# num_duplicates_after = df.duplicated().sum()
# print(f"Number of duplicate rows found and removed: {num_duplicates_before}")
# print(f"Shape after dropping duplicates: {df.shape}")

# # 3.2. Irrelevant columns removal
# print(f"Shape before dropping irrelevant columns: {df.shape}")
# irrelevant_cols = ['Order', 'PID']
# df.drop(columns=irrelevant_cols, inplace=True)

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
# df = df[z_scores_grlivarea <= 3]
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
# df = df[z_scores_saleprice <= 3]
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

# # 5.1 Create HouseAge = 'Yr Sold' - 'Year Built'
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

# # 5.4. Impute missing numerical values: SimpleImputer() is  used to fill in (impute) missing values in your dataset.
# num_imputer = SimpleImputer(strategy='mean') # mean is used
# df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols]) # Handles any remaining numericals (should be none as done before)

# # 5.5. Standardization: Standardizes numerical features; StandardScaler() standardizes numerical features by removing the mean and scaling to unit variance
# # Standardization: Make columns have mean of 0, standard deviation of 1 (z-score)
# scaler = StandardScaler()
# df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# # 5.6. Impute missing categorical values: SimpleImputer() is  used to fill in (impute) missing values in your dataset.
# cat_imputer = SimpleImputer(strategy='most_frequent') # most_frequent is used
# df[categorical_cols]  = cat_imputer.fit_transform(df[categorical_cols]) # Handles any remaining categoricals (should be none as done before)

# # 5.7. OneHotEncoder: One-hot encoding is a method to convert categorical variables into a numerical format that machine learning models can understand.
# '''
# OneHotEncoder: Transform options (like 'red', 'green', 'blue') in a Color categorical column into columns (like 'red', 'green', 'blue') in a format like this:
# Color	â†’	red	green	blue
# red	â†’	  1	0	0
# green	â†’	0	1	0
# blue	â†’	0	0	1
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

# # --- 6. Target Engineering â€“ Create Price Tiers ---
# print(datetime.datetime.now())
# print("\n\n--- 6. Target Engineering â€“ Create Price Tiers ---")
# # pd.qcut divides a numeric variable SalePrice into equal-sized quantile bins: PriceCategory
# # This transformation is common in machine learning when we want to convert a regression task into a classification task.
# print(datetime.datetime.now())
# df['PriceCategory'], bins = pd.qcut(df['SalePrice'], q=3, retbins=True, labels=['Low', 'Medium', 'High'])
# print("PriceCategory Ranges:", bins)
# for label, lower, upper in zip(['Low', 'Medium', 'High'], bins[:-1], bins[1:]):
#     print(f"{label}: ${lower:,.0f} - ${upper:,.0f}")

# # Map categories to 'Low': 0, 'Medium': 1, 'High': 2
# price_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
# df['PriceCategory'] = df['PriceCategory'].map(price_mapping)
# print("\nPriceCategory Mapping: ", price_mapping)
# df.drop('SalePrice', axis=1, inplace=True) # SalePrice not needed anymore

# # Visualize input data distribution
# print(datetime.datetime.now())
# plt.figure(figsize=(6,4))
# sns.countplot(x=df['PriceCategory'].map({v: k for k, v in price_mapping.items()}), order=['Low', 'Medium', 'High'], palette="pastel")
# plt.xlabel("PriceCategory")
# plt.ylabel("Count")
# plt.title("PriceCategory Distribution in Dataset")
# plt.show()

# # --- 7. Split Data into Training and Testing Sets ---
# print(datetime.datetime.now())
# print("\n\n--- 6. Split Data into Training and Testing Sets ---")
# X = df.drop('PriceCategory', axis=1)
# y = df['PriceCategory']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 20% test, 80% training
# print(f"Training set shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
# print(f"Testing set shape: X_test: {X_test.shape}, y_test: {y_test.shape}")

# def evaluation_metrics(y_true, y_pred, model_name="Model"):
#     """
#     Calculates and prints classification report and displays confusion matrix.
#     Args:
#         y_true (array-like): True labels.
#         y_pred (array-like): Predicted labels.
#         model_name (str, optional): Name of the model for display purposes. Defaults to "Model".

#     # Model Evaluation; Evaluates a trained model using classification report and confusion matrix.
#     # Accuracy = (True Positives + True Negatives) / (True Positives + True Negatives + False Positives + False Negatives) ; The proportion of correctly predicted instances out of the total instances.
#     # Precision = True Positives / (True Positives + False Positives) ; The proportion of correctly predicted positive instances out of all predicted positives.
#     # Recall = True Positives / (True Positives + False Negatives) ; The proportion of correctly predicted positive instances out of all actual positives (Sensitivity)
#     # F1 Score = 2 Ã— (Precision Ã— Recall) / (Precision + Recall) ; The harmonic mean of precision and recall, balancing both metrics.
#     # Support column; shows how many samples in each category
#     # A confusion matrix; is a table that is used to define the performance of a classification algorithm.
#     """
#     print(f"\n--- House Price Classification Metrics for {model_name} ---")
#     print(f"\nAccuracy - {model_name}: {accuracy_score(y_true, y_pred)}")

#     # Define the target names for the classification report
#     target_names = ['Low', 'Medium', 'High']
#     print(f"\nClassification Report - {model_name}:\n {classification_report(y_true, y_pred, target_names=target_names)}")

#     plt.figure(figsize=(6, 4))
#     unique_labels = np.unique(y_true)
#     label_map = {0: 'Low', 1: 'Medium', 2: 'High'}  # Create a mapping for the labels to display 'Low', 'Medium', 'High' in the confusion matrix
#     display_labels = [label_map[label] for label in sorted(unique_labels)] # Ensure labels are sorted for correct mapping
#     sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues', xticklabels=display_labels, yticklabels=display_labels)
#     plt.xlabel('Predicted Labels')
#     plt.ylabel('True Labels')
#     plt.title(f'Confusion Matrix - {model_name}')
#     plt.tight_layout()
#     plt.show()

# # --- 7.1. Fit the model - Training the Random Forest model ---
# print(datetime.datetime.now())
# print("\n\n--- 7.1. Fit the model - Training the Random Forest model ---")
# # Random Forest is an ensemble learning method that operates by constructing a multitude of decision trees
# # at training time and outputting the class that is the mode (most frequently predicted) of the classes (classification) or mean prediction of the individual trees (regression )
# # It is known for its high accuracy and robustness to overfitting.

# rf = RandomForestClassifier(random_state=42)
# rf.fit(X_train, y_train)
# y_pred_rf = rf.predict(X_test)

# evaluation_metrics(y_test, y_pred_rf, "Random Forest")

# # --- 7.2. Random Forest - Hyperparameter Optimization with GridSearchCV ---
# print(datetime.datetime.now())
# print("\n\n--- 7.2. Random Forest - Hyperparameter Optimization with GridSearchCV ---")
# # Hyperparameter tuning is the process of finding the best combination of hyperparameters for a machine learning model to improve its performance.
# # GridSearchCV: Exhaustive search over a manually specified parameter grid.
# # RandomizedSearchCV: Randomly samples a given number of parameter combinations from specified distributions.
# # The hyperparameter tuning with GridSearchCV did not improve the model â€” but this is actually quite common, especially when the model is already performing close to its optimal capacity.
# print(datetime.datetime.now())
# param_grid = {
#     'n_estimators': [100, 200],
#     'max_depth': [10, 20, None],
#     'min_samples_split': [2, 5],
#     'min_samples_leaf': [1, 2],
# }

# # grid_search = GridSearchCV(rf, param_grid, cv=3, n_jobs=-1, verbose=1) # Accuracy - House Price Classification - RF Tuned: 0.861
# grid_search = GridSearchCV(rf, param_grid, cv=5, n_jobs=-1, verbose=1) # Accuracy - House Price Classification - RF Tuned: 0.861

# grid_search.fit(X_train, y_train)

# print("Best Parameters - Random Forest Tuned - GridSearchCV:", grid_search.best_params_)
# tuned_rf_gs = grid_search.best_estimator_
# y_pred_tuned_rf_gs = tuned_rf_gs.predict(X_test)

# evaluation_metrics(y_test, y_pred_tuned_rf_gs, "Random Forest Tuned - GridSearchCV")

# # --- 7.3. Random Forest - Hyperparameter Optimization with RandomizedSearchCV ---
# print(datetime.datetime.now())
# print("\n\n--- 7.3. Random Forest - Hyperparameter Optimization with RandomizedSearchCV  ---")
# # The hyperparameter tuning with RandomizedSearchCV did not improve the model either

# param_dist = {
#     'n_estimators': [100, 200, 300, 500],
#     'max_depth': [10, 20, 30, None],
#     'min_samples_split': [2, 5, 10],
#     'min_samples_leaf': [1, 2, 4],
#     'bootstrap': [True, False]
# }

# random_search = RandomizedSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced'), param_distributions=param_dist, n_iter=20, cv=5, n_jobs=-1, verbose=1)
# random_search.fit(X_train, y_train)

# print("Best Parameters - Random Forest Tuned - RandomizedSearchCV:", random_search.best_params_)
# tuned_rf_rs = random_search.best_estimator_
# y_pred_tuned_rf_rs = tuned_rf_rs.predict(X_test)

# evaluation_metrics(y_test, y_pred_tuned_rf_rs, "Random Forest Tuned - RandomizedSearchCV")

# # --- 7.4. XGBoost - Gradient Boosting Method ---
# print(datetime.datetime.now())
# print("\n\n--- 7.4. XGBoost - Gradient Boosting Method  ---")
# # XGBoost and LightGBM are both powerful Gradient Boosting Frameworks widely used for supervised machine learning tasks (especially classification and regression).
# # XGBoost: More controlled, less overfitting. Slower training, potentially less accurate.
# # LightGBM: Usually faster and more accurate, but can overfit on small datasets. Prone to overfitting without regularization.
# #
# # XGBoost (Extreme Gradient Boosting) is an optimized distributed gradient boosting library designed to be
# # highly efficient, flexible, and portable. It implements machine learning algorithms under the Gradient Boosting framework.
# # XGBoost provides a parallel tree boosting that solves many data science problems in a fast and accurate way.

# # Train XGBoost
# xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
# xgb.fit(X_train, y_train)

# # Predict
# y_pred_xgb = xgb.predict(X_test)

# evaluation_metrics(y_test, y_pred_xgb, "XGBoost")

# # --- 7.5. XGBoost - Hyperparameter Optimization with GridSearchCV ---
# print(datetime.datetime.now())
# print("\n\n--- 7.5. XGBoost - Hyperparameter Optimization with GridSearchCV  ---")

# # Define hyperparameter grid
# param_grid = {
#     'n_estimators': [100, 200],
#     'max_depth': [3, 6, 10],
#     'learning_rate': [0.01, 0.1, 0.3],
#     'subsample': [0.8, 1],
#     'colsample_bytree': [0.8, 1]
# }

# # Initialize base model
# xgb_base = XGBClassifier(
#     objective='multi:softmax', # objective='multi:softmax' is used since itâ€™s a 3-class classification task.
#     num_class=3,               # num_class=3 tells XGBoost how many classes exist.
#     use_label_encoder=False,
#     eval_metric='mlogloss',
#     random_state=42
# )

# # Grid Search
# grid_search = GridSearchCV(
#     estimator=xgb,
#     param_grid=param_grid,
#     scoring='accuracy',
#     n_jobs=-1,
#     cv=3,
#     verbose=1
# )

# grid_search.fit(X_train, y_train)

# # Best model
# tuned_xgb = grid_search.best_estimator_
# print("Best Parameters - XGBoost Tuned - GridSearchCV:", grid_search.best_params_)

# # Predict and evaluate
# y_pred_tuned_xgb = tuned_xgb.predict(X_test)

# evaluation_metrics(y_test, y_pred_tuned_xgb, "XGBoost Tuned - GridSearchCV")

# # --- 7.6. LightGBM - Gradient Boosting Method---
# print(datetime.datetime.now())
# print("\n\n--- LightGBM - Gradient Boosting Method ---")
# # LightGBM (Light Gradient Boosting Machine) is a gradient boosting framework that uses tree-based learning algorithms.
# # It is designed to be distributed and efficient with the following advantages: faster training speed and higher efficiency,
# # lower memory usage, better accuracy, support of parallel, distributed, and GPU learning, and capability of handling large-scale data.

# lgb = LGBMClassifier(random_state=42)
# lgb.fit(X_train, y_train)

# # Predict and evaluate
# y_pred_lgb = lgb.predict(X_test)

# evaluation_metrics(y_test, y_pred_lgb, "LightGBM")

# # --- 7.7. LightGBM - Hyperparameter Optimization with GridSearchCV---
# print(datetime.datetime.now())
# print("\n\n--- 7.7. LightGBM - Hyperparameter Optimization with GridSearchCV  ---")

# # Define parameter grid
# param_grid = {
#     'n_estimators': [100, 200],
#     'max_depth': [5, 10, -1],
#     'learning_rate': [0.01, 0.1, 0.3],
#     'num_leaves': [31, 50],
#     'subsample': [0.8, 1.0],
#     'colsample_bytree': [0.8, 1.0],
# }

# # Grid Search
# grid_search = GridSearchCV(
#     estimator=lgb,
#     param_grid=param_grid,
#     scoring='accuracy',
#     cv=3,
#     n_jobs=-1,
#     verbose=1
# )

# grid_search.fit(X_train, y_train)

# # Evaluate best model
# tuned_lgb = grid_search.best_estimator_
# print("Best Parameters - LightGBM Tuned - GridSearchCV:", grid_search.best_params_)

# # Predict and evaluate
# y_pred_tuned_lgb = tuned_lgb.predict(X_test)

# evaluation_metrics(y_test, y_pred_tuned_lgb, "LightGBM Tuned - GridSearchCV")

# # --- 7.8. K-Nearest Neighbors (KNN) ---
# print(datetime.datetime.now())
# print("\n\n--- 7.8. K-Nearest Neighbors (KNN)  ---")
# # K-Nearest Neighbors (KNN) is a type of instance-based learning, or lazy learning, where the function is only
# # approximated locally and all computation is deferred until classification.
# # The KNN algorithm assumes that similar things exist in close proximity. In other words, similar things are near to each other.
# # It classifies a new data point based on the majority class of its 'K' closest neighbors in the feature space.
# # It is sensitive to feature scaling.

# # Scale features for KNN
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # Train KNN Model
# knn = KNeighborsClassifier(n_neighbors=5) # Using 5 neighbors as a starting point
# knn.fit(X_train_scaled, y_train)

# # Predict
# y_pred_knn = knn.predict(X_test_scaled)

# evaluation_metrics(y_test, y_pred_knn, "KNN")

# # --- 7.9. KNN - Hyperparameter Optimization with GridSearchCV ---
# print(datetime.datetime.now())
# print("\n\n--- 7.9. KNN - Hyperparameter Optimization with GridSearchCV ---")

# # Define parameter grid for KNN
# param_grid_knn = {
#     'n_neighbors': [3, 5, 7, 9, 11, 13, 15],
#     'weights': ['uniform', 'distance'],
#     'metric': ['euclidean', 'manhattan', 'minkowski']
# }

# # Initialize KNN for Grid Search
# knn_gs = KNeighborsClassifier()

# # Grid Search
# grid_search_knn = GridSearchCV(
#     estimator=knn_gs,
#     param_grid=param_grid_knn,
#     scoring='accuracy',
#     cv=5, # Using 5-fold cross-validation
#     n_jobs=-1, # Use all available cores
#     verbose=1
# )

# # Fit Grid Search on scaled data
# grid_search_knn.fit(X_train_scaled, y_train)

# # Best model
# tuned_knn_gs = grid_search_knn.best_estimator_
# print("\nBest Parameters - KNN Tuned - GridSearchCV:", grid_search_knn.best_params_)

# # Predict and evaluate with the best KNN model
# y_pred_tuned_knn_gs = tuned_knn_gs.predict(X_test_scaled)

# evaluation_metrics(y_test, y_pred_tuned_knn_gs, "KNN Tuned - GridSearchCV")

# # --- 7.10. KNN - Hyperparameter Optimization with RandomizedSearchCV ---
# print(datetime.datetime.now())
# print("\n\n--- 7.10. KNN - Hyperparameter Optimization with RandomizedSearchCV ---")

# # Define parameter distributions for RandomizedSearchCV for KNN
# # Using a slightly wider range for n_neighbors and incorporating a few more options
# param_dist_knn = {
#     'n_neighbors': np.arange(3, 21, 2), # Neighbors from 3 to 19 (odd numbers)
#     'weights': ['uniform', 'distance'],
#     'metric': ['euclidean', 'manhattan', 'minkowski']
# }

# # Initialize KNN for Randomized Search
# knn_rs = KNeighborsClassifier()

# # Randomized Search
# random_search_knn = RandomizedSearchCV(
#     estimator=knn_rs,
#     param_distributions=param_dist_knn,
#     n_iter=20, # Number of parameter settings that are sampled. Trade-off between runtime and effectiveness.
#     scoring='accuracy',
#     cv=5, # Using 5-fold cross-validation
#     n_jobs=-1, # Use all available cores
#     random_state=42, # For reproducibility
#     verbose=1
# )

# # Fit Randomized Search on scaled data
# random_search_knn.fit(X_train_scaled, y_train)

# # Best model
# tuned_knn_rs = random_search_knn.best_estimator_
# print("\nBest Parameters - KNN Tuned - RandomizedSearchCV:", random_search_knn.best_params_)

# # Predict and evaluate with the best KNN model from RandomizedSearchCV
# y_pred_tuned_knn_rs = tuned_knn_rs.predict(X_test_scaled)

# evaluation_metrics(y_test, y_pred_tuned_knn_rs, "KNN Tuned - RandomizedSearchCV")

# # --- 8. Model Comparisons ---
# print(datetime.datetime.now())
# print("\n\n--- 8. Model Comparisons  ---")

# def compare_models(models, X_test, y_test, X_test_scaled, target_names=['Low', 'Medium', 'High']):
#     """
#     Compares the performance of multiple trained classification models using accuracy,
#     precision, recall, and f1-score, and visualizes them with a single grouped bar chart.

#     Args:
#         models (dict): A dictionary where keys are model names (str) and values are the trained model objects.
#         X_test (DataFrame or array-like): The test features (unscaled).
#         y_test (Series or array-like): The true labels for the test set.
#         X_test_scaled (DataFrame or array-like): The scaled test features (for KNN).
#         target_names (list): List of target class names.
#     """
#     print("\n--- Comparing All Models - House Price Classification ---")
#     results = []

#     for name, model in models.items():
#         if name == "KNN" or name == "KNN Tuned - GridSearchCV" or name == "KNN Tuned - RandomizedSearchCV":
#             y_pred = model.predict(X_test_scaled)
#         else:
#             y_pred = model.predict(X_test)

#         accuracy = accuracy_score(y_test, y_pred)
#         # Use 'weighted' average for precision, recall, f1-score for imbalanced datasets
#         precision = precision_score(y_test, y_pred, average='weighted')
#         recall = recall_score(y_test, y_pred, average='weighted')
#         f1 = f1_score(y_test, y_pred, average='weighted')

#         results.append({
#             'Model': name,
#             'Accuracy': accuracy,
#             'Precision': precision,
#             'Recall': recall,
#             'F1-Score': f1
#         })

#     results_df = pd.DataFrame(results).set_index('Model')
#     print("\n--- Model Comparison Summary ---")
#     # Print the summary table, sorted by Accuracy
#     print(results_df.sort_values(by='Accuracy', ascending=False).to_string(float_format="%.4f"))

#     # --- Plotting the comparison for all metrics in one grouped bar chart ---
#     results_melted = results_df.reset_index().melt(id_vars='Model', var_name='Metric', value_name='Score')

#     plt.figure(figsize=(14, 8))
#     sns.barplot(x='Model', y='Score', hue='Metric', data=results_melted, palette='tab10')
#     plt.xlabel("Model")
#     plt.ylabel("Score")
#     plt.title("Comparison of Model Performance Metrics - House Price Classification")
#     plt.ylim(0, 1) # Metrics are between 0 and 1
#     plt.xticks(rotation=45, ha='right')
#     plt.legend(title="Metric", bbox_to_anchor=(1.05, 1), loc='upper left')
#     plt.tight_layout()
#     plt.show()

# # Collect all trained models
# trained_models = {
#     "Random Forest": rf,
#     "Random Forest Tuned - GridSearchCV": tuned_rf_gs,
#     "Random Forest Tuned - RandomizedSearchCV": tuned_rf_rs,
#     "XGBoost": xgb,
#     "XGBoost Tuned - GridSearchCV": tuned_xgb,
#     "LightGBM": lgb,
#     "LightGBM Tuned - GridSearchCV": tuned_lgb,
#     "KNN": knn,
#     "KNN Tuned - GridSearchCV": tuned_knn_gs,
#     "KNN Tuned - RandomizedSearchCV": tuned_knn_rs
# }

# # Now call the comparison function with scaled data for KNN
# compare_models(trained_models, X_test, y_test, X_test_scaled)

# # --- 9. Voting Classifier Ensemble ---
# print(datetime.datetime.now())
# print("\n\n--- 9. Voting Classifier Ensemble  ---")
# # A Voting Classifier is an ensemble machine learning model that combines the predictions from multiple different models and
# # makes a final prediction based on majority voting (for classification) or averaging (for regression).

# # Define the voting ensemble
# voting_clf = VotingClassifier(
#     estimators=[ # base models
#         ('rf', tuned_rf_gs),   # Random Forest - GridSearchCV
#         ('xgb', tuned_xgb),    # XGBoost - GridSearchCV
#         ('lgb', tuned_lgb)     # LightGBM - GridSearchCV
#     ],
#     voting='soft'  # Use 'soft' voting for probability-based voting
# )

# # Train the ensemble
# voting_clf.fit(X_train, y_train)

# # Predict
# y_pred_voting = voting_clf.predict(X_test)

# # Evaluate
# evaluation_metrics(y_test, y_pred_voting, "VotingClassifier: Tuned (Random Forest + XGBoost + LightGBM)")

# # --- 10. Model Improvement ---
# print("\n\n--- 16. Model Improvement ---")

# print("# Key Observations:")
# print("- LightGBM models, particularly 'LightGBM Tuned - GridSearchCV', demonstrated the highest performance with an accuracy of approximately 87.06%.")
# print("- The base LightGBM model also performed very well, achieving an accuracy of around 86.89%, indicating its strong suitability for this dataset.")
# print("- XGBoost models also showed robust performance, with the base XGBoost achieving 86.54% accuracy. The tuned XGBoost was slightly lower at 86.01%.")
# print("- Random Forest models were decent, with 'Random Forest Tuned - RandomizedSearchCV' being the best among them at 84.97% accuracy. This was slightly better than the base Random Forest (84.27%) and the GridSearchCV tuned version (84.09%).")
# print("- K-Nearest Neighbors (KNN) models, even after tuning and feature scaling, significantly underperformed compared to the tree-based ensemble methods. The best KNN models achieved around 77.62% accuracy, a noticeable improvement from the base KNN's 71.50%, but still lagging behind.")
# print("- Overall, ensemble methods like LightGBM and XGBoost appear to be more effective for this house price classification task than KNN.")
# print("- Hyperparameter tuning provided benefits, especially for LightGBM and KNN. For Random Forest, RandomizedSearchCV was more effective than GridSearchCV in this instance. For XGBoost, the base model slightly outperformed the GridSearchCV tuned version, suggesting the default parameters were already quite good or the search space could be further optimized.")
# print("\n---")
# print("# Recommendations and Next Steps:")
# print("\n1. Understand *Why* Your Model Predicts What It Does (Explainability):")
# print("   - Go beyond overall accuracy. Use tools like SHAP or LIME to see which features most influence your model's predictions for individual houses or on average.")
# print("   - This builds trust, helps debug, and can reveal surprising insights about what drives price categories.")
# print("\n2. Build More Powerful Ensembles (Stacking):")
# print("   - We've used a Voting Classifier. The next step is 'Stacking'.")
# print("   - Stacking involves training a new model (a meta-learner) on the predictions of your current best models. It can often capture more complex patterns and boost performance.")
# print("\n3. Streamline Your Workflow with Advanced Pipelines:")
# print("   - Use scikit-learn's `Pipeline` more extensively, combined with `ColumnTransformer`.")
# print("   - This allows you to bundle all preprocessing steps (like scaling for numerical features and one-hot encoding for categorical ones) for different columns neatly within a single object that feeds into your model. It's cleaner, less error-prone, and essential for robust cross-validation.")
# print("\n4. Explore Models Designed for Categorical Data (e.g., CatBoost):")
# print("   - Try an algorithm like CatBoost, which is specifically designed to handle categorical features intelligently without requiring as much manual preprocessing (like one-hot encoding) and often yields strong results with less tuning.")

# print("Process ended...")
# print(datetime.datetime.now())