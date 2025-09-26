# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime


# Start Time
print("\nProcess started...")
print(datetime.datetime.now())


# Load the Dataset
df = pd.read_csv("DQN1 Dataset.csv")


# Drop Irrelevant Data
print(f"\nShape before dropping irrelevant columns: {df.shape}")
irrelevant_cols = ['datetimeEpoch']
df.drop(columns=irrelevant_cols, inplace=True)

print(f"Dropped irrelevant columns: {irrelevant_cols}")
print(f"Shape after dropping columns: {df.shape}")
print(datetime.datetime.now())


# Initial Data Inspection
print("Dataset Loaded:")
print(f"Shape: {df.shape}")

print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())


# Find unique indentifiers per row
print("\n")
print([col for col in df.columns if df[col].nunique() == len(df)])  # checks if the number of unique values in the column is equal to the total number of rows
    # ['sunriseEpoch', 'sunsetEpoch']

print("\nColumns List:")
print(df.columns)

print("\n")
print(print(datetime.datetime.now()))


# EDA
print("\nExploratory Data Analysis:")
print("\nData Types:")
print(df.info())


# Descriptive Statistics
print("\nDescriptive Statistics:")
'''
count: Number of non-null values
mean: Average value
std: Standard deviation
min: Minimum value
25%: 1st quartile (25th percentile)
50%: Median (50th percentile)
75%: 3rd quartile (75th percentile)
max: Maximum value
'''
print(df.describe().T)


# Historgram of Health Risk Score: look for skewness, outliers, or peaks
plt.figure(figsize=(10, 6))
sns.histplot(df['dew'], kde=True)
plt.title('Distribution of dew')
plt.xlabel('dew')
plt.ylabel('Frequency')
plt.show()

# # All Histograms for all features: look for skewness, outliers, or peaks
# print("\nHistograms for all numerical features:")
# df.select_dtypes("number").hist(bins=20, figsize=(12, 24), edgecolor="black", layout=(10, 4))
# plt.subplots_adjust(hspace=0.8, wspace=0.8)
# plt.show()


# Box Plot of Health Risk Score to identify any outliers
# Shows distribution, variance, spread, and skewness in the dataset
plt.figure(figsize=(10, 6))
sns.boxplot(x=df['dew'])
plt.title('Box Plot of dew')
plt.show()


# Scatter Plot: CO2 vs Health Risk Score
# Shows relationship correlation between the variables with clusters, trends, or outliers
plt.figure(figsize=(10, 6))
sns.scatterplot(x='dew', y='healthRiskScore', data=df)
plt.title('dew vs. healthRiskScore')
plt.xlabel('dew')
plt.ylabel('healthRiskScore')
plt.show()



# # Select numeric columns except target
# numeric_cols = df.select_dtypes("number").columns.drop(["healthRiskScore", "month", "dayOfWeek"])

# # Split into two halves
# midpoint = len(numeric_cols) // 2
# first_half = numeric_cols[:midpoint]
# second_half = numeric_cols[midpoint:]

# # Function to plot scatterplots
# def plot_scatter(cols, page_title):
#     n_cols = 3  # number of plots per row
#     n_rows = (len(cols) + n_cols - 1) // n_cols  # calc needed rows

#     fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 5))
#     axes = axes.flatten()

#     for i, col in enumerate(cols):
#         axes[i].scatter(df[col], df["healthRiskScore"], alpha=0.6, edgecolor="k")
#         axes[i].set_xlabel(col)
#         axes[i].set_ylabel("Health Risk Score")

#     # Hide any unused subplots
#     for j in range(i + 1, len(axes)):
#         axes[j].set_visible(False)

#     plt.suptitle(page_title, fontsize=16)
#     plt.tight_layout(pad=3.0, rect=[0, 0, 1, 0.97])  # pad + room for title
#     plt.show()

# # Page 1
# plot_scatter(first_half, "Scatterplots vs Health Risk Score (Page 1)")

# # Page 2
# plot_scatter(second_half, "Scatterplots vs Health Risk Score (Page 2)")