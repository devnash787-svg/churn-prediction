from pathlib import Path

import joblib
import pandas as pd

from churn_utils import FEATURE_COLUMNS

BASE_DIR = Path(__file__).parent

LOW_CUTOFF = 0.30
HIGH_CUTOFF = 0.60

model = joblib.load(BASE_DIR / "models" / "churn_model.joblib")
test_df = pd.read_csv(BASE_DIR / "data" / "test.csv")

scores = model.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
result = pd.DataFrame({"score": scores, "churned": test_df["Churn"].values})

result["band"] = pd.cut(
    result["score"],
    bins=[-0.001, LOW_CUTOFF, HIGH_CUTOFF, 1.001],
    labels=["Low (<0.30)", "Medium (0.30-0.60)", "High (>=0.60)"],
)

summary = result.groupby("band", observed=True)["churned"].agg(
    customers="count", churned="sum", actual_churn_rate="mean"
)
summary["actual_churn_rate"] = (summary["actual_churn_rate"] * 100).round(2)
summary["share_of_customers_%"] = (summary["customers"] / len(result) * 100).round(2)

print(summary)
print("\nTotal customers:", int(summary["customers"].sum()), "(1407 hona chahiye)")
print("Total churned  :", int(summary["churned"].sum()), "(374 hona chahiye)")