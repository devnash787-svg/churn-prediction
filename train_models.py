from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churn_utils import FEATURE_COLUMNS, build_preprocessor

pd.set_option("display.width", 200)

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

train_df = pd.read_csv(BASE_DIR / "data" / "train.csv")
test_df = pd.read_csv(BASE_DIR / "data" / "test.csv")

X_train, y_train = train_df[FEATURE_COLUMNS], train_df["Churn"]
X_test, y_test = test_df[FEATURE_COLUMNS], test_df["Churn"]

print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Test mein actual churners:", int(y_test.sum()), "| non-churners:", int((y_test == 0).sum()))

models = {
    "Dummy (always No)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=200,
        class_weight="balanced",
        random_state=42,
    ),
}

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_rows = []
test_rows = []
fitted = {}

for name, model in models.items():
    print(f"\nTraining: {name} ...")
    pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])

    # 1. Cross-validation sirf TRAIN data pe (model chunne ke liye)
    cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    cv_rows.append(
        {
            "model": name,
            "accuracy": cv_res["test_accuracy"].mean(),
            "precision": cv_res["test_precision"].mean(),
            "recall": cv_res["test_recall"].mean(),
            "f1": cv_res["test_f1"].mean(),
            "roc_auc": cv_res["test_roc_auc"].mean(),
        }
    )

    # 2. Poore train pe fit, test pe ek baar evaluate (final report)
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    test_rows.append(
        {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "TN": tn,
        }
    )
    print(f"  Test confusion matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  Check: TN+FP+FN+TP = {tn + fp + fn + tp} (1407 hona chahiye), FN+TP = {fn + tp} (374 hona chahiye)")

cv_df = pd.DataFrame(cv_rows).set_index("model").round(3)
test_df_res = pd.DataFrame(test_rows).set_index("model")
test_df_res[["accuracy", "precision", "recall", "f1", "roc_auc"]] = test_df_res[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].round(3)

print("\n===== CROSS-VALIDATION (5-fold, train data) =====")
print(cv_df.to_string())

print("\n===== TEST SET (1407 customers, final report) =====")
print(test_df_res.to_string())

# Logistic Regression ke sabse bade coefficients (association dekhne ke liye, causation nahi)
lr_pipe = fitted["Logistic Regression"]
names = lr_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lr_pipe.named_steps["model"].coef_[0], index=names).sort_values()
print("\nLogistic Regression: churn ki taraf SABSE ZYADA dhakelne wale features:")
print(coefs.tail(8).round(3).to_string())
print("\nLogistic Regression: churn se SABSE ZYADA door dhakelne wale features:")
print(coefs.head(8).round(3).to_string())

# Results save karo
cv_df.to_csv(MODELS_DIR / "cv_results.csv")
test_df_res.to_csv(MODELS_DIR / "test_results.csv")
print("\nSaved: models/cv_results.csv and models/test_results.csv")