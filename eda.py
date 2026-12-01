from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # charts sirf file mein save honge, window nahi khulegi

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "telco_clean.csv")
df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

overall_rate = df["ChurnFlag"].mean() * 100
total_churned = int(df["ChurnFlag"].sum())
print(f"Overall churn rate: {overall_rate:.2f}% ({total_churned} of {len(df)} customers)")

# ---------- 1. Categorical columns: churn rate group ke hisaab se ----------
cat_cols = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "gender",
]

for col in cat_cols:
    summary = df.groupby(col)["ChurnFlag"].agg(customers="count", churned="sum", churn_rate="mean")
    summary["churn_rate"] = (summary["churn_rate"] * 100).round(2)
    print(f"\n--- Churn rate by {col} ---")
    print(summary)
    # verification: group ke churned customers ka total overall se match hona chahiye
    print("Check (churned total matches overall):", int(summary["churned"].sum()) == total_churned)


# ---------- 2. Tenure groups ----------
df["TenureGroup"] = pd.cut(
    df["tenure"], bins=[0, 12, 24, 48, 72], labels=["1-12", "13-24", "25-48", "49-72"]
)
tenure_summary = df.groupby("TenureGroup", observed=True)["ChurnFlag"].agg(
    customers="count", churned="sum", churn_rate="mean"
)
tenure_summary["churn_rate"] = (tenure_summary["churn_rate"] * 100).round(2)
print("\n--- Churn rate by tenure group (months) ---")
print(tenure_summary)
print("Check (churned total matches overall):", int(tenure_summary["churned"].sum()) == total_churned)

# ---------- 3. Numeric columns: churn karne walon vs nahi karne walon ----------
print("\n--- Numeric columns by Churn (median) ---")
print(df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].median().round(2))
print("\n--- Numeric columns by Churn (mean) ---")
print(df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2))


# ---------- 4. Charts ----------
sns.set_theme(style="whitegrid")


def plot_rate(data, col, filename, title):
    rate = data.groupby(col, observed=True)["ChurnFlag"].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(rate.index.astype(str), rate.values, color="#4C78A8")
    ax.axhline(overall_rate, color="red", linestyle="--", label=f"Overall: {overall_rate:.1f}%")
    ax.bar_label(ax.containers[0], fmt="%.1f%%")
    ax.set_title(title)
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel("")
    ax.legend()
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(IMG_DIR / filename, dpi=120)
    plt.close(fig)


plot_rate(df, "Contract", "churn_by_contract.png", "Churn rate by Contract type")
plot_rate(df, "InternetService", "churn_by_internet.png", "Churn rate by Internet service")
plot_rate(df, "PaymentMethod", "churn_by_payment.png", "Churn rate by Payment method")
plot_rate(df, "TenureGroup", "churn_by_tenure_group.png", "Churn rate by Tenure group (months)")

# Tenure distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(
    data=df, x="tenure", hue="Churn", bins=24, stat="density", common_norm=False, element="step", ax=ax
)
ax.set_title("Tenure distribution: churned vs not churned")
plt.tight_layout()
fig.savefig(IMG_DIR / "tenure_distribution.png", dpi=120)
plt.close(fig)

# Monthly charges boxplot
fig, ax = plt.subplots(figsize=(6, 4.5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=ax)
ax.set_title("Monthly charges: churned vs not churned")
plt.tight_layout()
fig.savefig(IMG_DIR / "monthly_charges_boxplot.png", dpi=120)
plt.close(fig)

print("\nCharts saved in the images folder:")
for f in sorted(IMG_DIR.glob("*.png")):
    print(" -", f.name)