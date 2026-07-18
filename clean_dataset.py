import pandas as pd
import os

input_file = r"C:\Users\HP\Downloads\isro hack\delhi.csv"
output_file = r"C:\Users\HP\Downloads\isro hack\delhi_cleaned.csv"

print("Loading dataset...")
df = pd.read_csv(input_file)
print(f"Original shape: {df.shape}")

# Identify columns containing 'sum' or 'count' (case-insensitive)
cols_to_drop = [col for col in df.columns if 'sum' in col.lower() or 'count' in col.lower()]
print(f"Columns to drop: {cols_to_drop}")

# Drop those columns
df = df.drop(columns=cols_to_drop)

# Remove rows with any null values
print("Removing rows with null values...")
initial_rows = len(df)
df = df.dropna()
final_rows = len(df)
print(f"Removed {initial_rows - final_rows} rows containing null values.")
print(f"Cleaned shape: {df.shape}")

# Save the cleaned file
print("Saving cleaned dataset...")
df.to_csv(output_file, index=False)
print(f"Cleaned dataset saved successfully to {output_file}")
