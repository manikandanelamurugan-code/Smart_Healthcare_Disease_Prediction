# ==========================================
# Smart Healthcare Disease Prediction
# Exploratory Data Analysis (EDA)
# ==========================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("../dataset/Training.csv")

# ------------------------------------------
# Display first 5 rows
# ------------------------------------------
print("\nFirst 5 Rows:")
print(df.head())

# ------------------------------------------
# Dataset Shape
# ------------------------------------------
print("\nDataset Shape:")
print(df.shape)

# ------------------------------------------
# Column Names
# ------------------------------------------
print("\nColumn Names:")
print(df.columns.tolist())

# ------------------------------------------
# Dataset Information
# ------------------------------------------
print("\nDataset Information:")
print(df.info())

# ------------------------------------------
# Statistical Summary
# ------------------------------------------
print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------------
# Missing Values
# ------------------------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------------------
# Duplicate Rows
# ------------------------------------------
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ------------------------------------------
# Target Variable (Disease)
# ------------------------------------------
print("\nDisease Count:")
print(df["prognosis"].value_counts())

# ------------------------------------------
# Number of Diseases
# ------------------------------------------
print("\nTotal Number of Diseases:")
print(df["prognosis"].nunique())

# ------------------------------------------
# Disease Distribution Plot
# ------------------------------------------
plt.figure(figsize=(10,8))

df["prognosis"].value_counts().plot(kind="bar")

plt.title("Disease Distribution")
plt.xlabel("Disease")
plt.ylabel("Count")
plt.xticks(rotation=90)

plt.tight_layout()
plt.show()

# ------------------------------------------
# Correlation Matrix (Optional)
# ------------------------------------------
# Remove the empty column
df = df.drop(columns=["Unnamed: 133"])

# Calculate correlation using only numeric columns
correlation = df.select_dtypes(include=["number"]).corr()

print("\nCorrelation Matrix Shape:")
print(correlation.shape)



# ------------------------------------------
# Conclusion
# ------------------------------------------
print("\n========== EDA Completed ==========")
print("Dataset Loaded Successfully")
print("No. of Rows :", df.shape[0])
print("No. of Columns :", df.shape[1])
print("No. of Diseases :", df['prognosis'].nunique())