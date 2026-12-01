from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn_utils import FEATURE_COLUMNS, add_features, build_preprocessor

BASE_DIR = Path(__file__).parent
CLEAN_PATH = BASE_DIR / "data" / "telco_clean.csv"
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "test.csv"

df = pd.read_csv(CLEAN_PATH)
print("Clean data shape:", df.shape)

# Naya feature banao
df = add_features(df)

# Verification: pehle 3 customers ke add-on services haath se gino
# (7590-VHVEG -> 1, 5575-GNVDE -> 2, 3668-QPYBK -> 2 hona chahiye)
print("\nNumAddOnServices (pehle 3 customers):")
print(df[["customerID", "NumAddOnServices"]].head(3))
print("NumAddOnServices min/max:", df["NumAddOnServices"].min(), df["NumAddOnServices"].max())

# Target ko 0/1 banao (Yes = 1, No = 0)
df["Churn"] = (df["Churn"] == "Yes").astype(int)

# Sirf kaam ke columns rakho
df = df[["customerID"] + FEATURE_COLUMNS + ["Churn"]]

# Train/test split: 80% / 20%, churn percent dono mein barabar (stratify)
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["Churn"], random_state=42
)

print("\nTrain shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("Train + Test =", len(train_df) + len(test_df), "(total", len(df), "hona chahiye)")

print("\nChurn % in train:", round(train_df["Churn"].mean() * 100, 2))
print("Churn % in test :", round(test_df["Churn"].mean() * 100, 2))
print("Churned customers in test:", int(test_df["Churn"].sum()))

overlap = set(train_df["customerID"]) & set(test_df["customerID"])
print("customerID jo train aur test dono mein hain:", len(overlap))
print("NaN in train/test:", int(train_df.isna().sum().sum()), "/", int(test_df.isna().sum().sum()))

# Preprocessor ka test: SIRF train pe fit, test pe sirf transform (data leakage se bachne ke liye)
pre = build_preprocessor()
X_train_t = pre.fit_transform(train_df[FEATURE_COLUMNS])
X_test_t = pre.transform(test_df[FEATURE_COLUMNS])
print("\nTransformed train shape:", X_train_t.shape)
print("Transformed test shape :", X_test_t.shape)

# Save
train_df.to_csv(TRAIN_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)
print("\nSaved:", TRAIN_PATH.name, "and", TEST_PATH.name)