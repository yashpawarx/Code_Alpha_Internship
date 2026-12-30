
# CodeAlpha Internship - Task 2
# Unemployment Analysis with Python

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df = pd.read_csv("Unemployment in India.csv")

# 2. Clean Column Names
df.columns = df.columns.str.strip()

print("UNEMPLOYMENT DATASET")
print(df.head())

print("\nDataset Information:")
df.info()

# 3. Remove Missing Values
df = df.dropna().copy()

# 4. Clean Date Column
df["Date"] = pd.to_datetime(
    df["Date"].astype(str).str.strip(),
    dayfirst=True,
    errors="coerce"
)

df = df.dropna(subset=["Date"])

# 5. Unemployment Rate Analysis
rate_col = "Estimated Unemployment Rate (%)"

print("\nAverage Unemployment Rate:")
print(round(df[rate_col].mean(), 2), "%")

print("\nHighest Unemployment Rate:")
print(round(df[rate_col].max(), 2), "%")

print("\nLowest Unemployment Rate:")
print(round(df[rate_col].min(), 2), "%")

# 6. Unemployment Rate Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df[rate_col], kde=True)
plt.title("Distribution of Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 7. Average Unemployment Rate by Region
region_data = df.groupby("Region")[rate_col].mean()
region_data = region_data.sort_values()

plt.figure(figsize=(10, 6))
region_data.plot(kind="bar")
plt.title("Average Unemployment Rate by Region")
plt.xlabel("Region")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# 8. Unemployment Rate Over Time
date_data = df.groupby("Date")[rate_col].mean()

plt.figure(figsize=(10, 5))
date_data.plot()
plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.grid()
plt.tight_layout()
plt.show()

# 9. Unemployment Rate by Area
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Area", y=rate_col)
plt.title("Unemployment Rate by Area")
plt.xlabel("Area")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.show()

# 10. Final Message
print("\nUnemployment Analysis Completed Successfully!")
