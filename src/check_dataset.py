import pandas as pd

DATA_FILE = "data/gestures.csv"


# Load dataset
df = pd.read_csv(DATA_FILE)


print("\n===== DATASET CHECK =====")

# Basic information
print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# Number of samples for each gesture
print("\nSamples per gesture:")
print(df["label"].value_counts())

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# First few rows
print("\nFirst 5 rows:")
print(df.head())

print("\n=========================")