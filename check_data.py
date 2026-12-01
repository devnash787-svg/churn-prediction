from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("Shape (rows, columns):", df.shape)

print("\nColumns aur data types:")
print(df.dtypes)

print("\nChurn counts:")
print(df["Churn"].value_counts())

print("\nChurn percentage:")
print((df["Churn"].value_counts(normalize=True) * 100).round(2))

print("\nDuplicate customerID:", df["customerID"].duplicated().sum())

blank_total = (df["TotalCharges"].astype(str).str.strip() == "").sum()
print("Blank TotalCharges values:", blank_total)

print("\nMissing values (NaN) per column:")
print(df.isna().sum()[df.isna().sum() > 0])

print("\nPehli 3 rows:")
print(df.head(3).T)