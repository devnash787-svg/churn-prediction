import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from churn_utils import FEATURE_COLUMNS, add_features, build_preprocessor

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
INFO_PATH = MODELS_DIR / "model_info.json"

train_df = pd.read_csv(BASE_DIR / "data" / "train.csv")
test_df = pd.read_csv(BASE_DIR / "data" / "test.csv")

X_train, y_train = train_df[FEATURE_COLUMNS], train_df["Churn"]
X_test, y_test = test_df[FEATURE_COLUMNS], test_df["Churn"]

# Final model: Gradient Boosting (train_models.py wale same settings)
pipe = Pipeline(
    [
        ("prep", build_preprocessor()),
        (
            "model",
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.05,
                max_iter=200,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
proba = pipe.predict_proba(X_test)[:, 1]
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

print("Test confusion matrix: TN=%d, FP=%d, FN=%d, TP=%d" % (tn, fp, fn, tp))
print("Pichle run se match (728, 305, 70, 304):", (tn, fp, fn, tp) == (728, 305, 70, 304))

metrics = {
    "accuracy": round(accuracy_score(y_test, pred), 3),
    "precision": round(precision_score(y_test, pred), 3),
    "recall": round(recall_score(y_test, pred), 3),
    "f1": round(f1_score(y_test, pred), 3),
    "roc_auc": round(roc_auc_score(y_test, proba), 3),
}
print("Test metrics:", metrics)

# Score ki jaanch: class_weight='balanced' se score asli probability se upar aa sakta hai
print("\nActual churn rate in test: %.2f%%" % (y_test.mean() * 100))
print("Average predicted score on test: %.2f%%" % (proba.mean() * 100))
print("Customers with score >= 0.5: %.2f%%" % ((proba >= 0.5).mean() * 100))

# Save
joblib.dump(pipe, MODEL_PATH)
size_kb = MODEL_PATH.stat().st_size / 1024
print("\nSaved:", MODEL_PATH.name, "| size: %.0f KB" % size_kb)

# Load karke verify
loaded = joblib.load(MODEL_PATH)
same = np.allclose(loaded.predict_proba(X_test)[:, 1], proba)
print("Loaded model ki predictions same hain:", same)

# Do namune ke customers
high_risk = {
    "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "tenure": 2, "MonthlyCharges": 85.0,
}
low_risk = {
    "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
    "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)",
    "tenure": 60, "MonthlyCharges": 65.0,
}
samples = add_features(pd.DataFrame([high_risk, low_risk]))
sample_scores = loaded.predict_proba(samples[FEATURE_COLUMNS])[:, 1]
print("\nNamune customer 1 (month-to-month, fiber, naya customer): score = %.3f" % sample_scores[0])
print("Namune customer 2 (two year, DSL, purana customer):      score = %.3f" % sample_scores[1])

# Model ki jaankari save karo (README aur app ke liye)
info = {
    "model": "HistGradientBoostingClassifier (class_weight=balanced)",
    "sklearn_version": sklearn.__version__,
    "python_version": sys.version.split()[0],
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "features": FEATURE_COLUMNS,
    "test_metrics": metrics,
}
INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
print("Saved:", INFO_PATH.name)
print("scikit-learn version:", sklearn.__version__)