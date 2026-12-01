from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
RAW_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
CLEAN_PATH = BASE_DIR / "data" / "telco_clean.csv"

df = pd.read_csv(RAW_PATH)
print("Raw shape:", df.shape)

# 1. Text columns mein aage-peeche ke extra spaces hatao
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# 2. TotalCharges ko text se number banao (blank ban jayega NaN)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

bad_rows = df[df["TotalCharges"].isna()]
print("\nTotalCharges blank wali rows:", len(bad_rows))
print(bad_rows[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]])

# 3. Un blank rows ko hatao
df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
print("\nBlank rows hatane ke baad shape:", df.shape)

# 4. Har categorical column ke unique values (typo check)
print("\nUnique values per categorical column:")
for col in df.select_dtypes(include="object").columns:
    if col != "customerID":
        print(f"{col}: {sorted(df[col].unique())}")

# 5. Numeric columns ka summary
print("\nNumeric summary:")
print(df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))

# 6. Sanity check: TotalCharges roughly tenure x MonthlyCharges hona chahiye
check = df[df["tenure"] > 0].copy()
check["ratio"] = check["TotalCharges"] / (check["tenure"] * check["MonthlyCharges"])
print("\nTotalCharges / (tenure x MonthlyCharges) ratio summary:")
print(check["ratio"].describe().round(3))

# 7. Final checks
print("\nTotal NaN values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("Churn percentage after cleaning:")
print((df["Churn"].value_counts(normalize=True) * 100).round(2))

# 8. Cleaned data nayi file mein save karo
df.to_csv(CLEAN_PATH, index=False)
print("\nSaved:", CLEAN_PATH.name, "| shape:", df.shape)