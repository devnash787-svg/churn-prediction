# Customer Churn Risk Predictor

A beginner-friendly end-to-end machine learning project: predict which telecom customers are likely to leave, and serve the model through a small Streamlit web app.

**Live app:** https://churn-risk-predictor-dev.streamlit.app/

_Trained locally on Python 3.10.11 and deployed on Python 3.11 with the same scikit-learn version (1.7.2). I checked two example customers: the deployed app gave the same scores as my laptop (2.7% and 86.6%). The free app may sleep when unused, so the first load can take a moment._

## Screenshots

**High-risk example (score 86.6%)**

![High risk inputs 1](images/app_high_risk_1_inputs.png)
![High risk inputs 2](images/app_high_risk_2_inputs.png)
![High risk result](images/app_high_risk_3_result.png)

**Low-risk example (score 2.7%)**

![Low risk inputs 1](images/app_low_risk_1_inputs.png)
![Low risk inputs 2](images/app_low_risk_2_inputs.png)
![Low risk result](images/app_low_risk_3_result.png)

## Dataset

IBM's public **Telco Customer Churn** sample dataset: 7,043 customers, 21 columns. It is a *fictional* company's data, so results here show the method, not any real business.

Download it (not stored in this repo):

```powershell
mkdir data
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data\Telco-Customer-Churn.csv"
```

## What I did

1. **Cleaning:** `TotalCharges` was stored as text and had 11 blank values. All 11 rows had `tenure = 0` (new customers with no bill yet) and none had churned, so I removed them. 7,032 rows remain, 26.58% churned.
2. **EDA:** churn rate by contract, tenure, internet service, payment method, etc. (see `images/`).
3. **Features:** dropped `customerID`, `gender` (no visible difference in churn rate) and `TotalCharges` (roughly `tenure x MonthlyCharges`). Added `NumAddOnServices` (how many of the 6 add-on services a customer has). Categorical columns are one-hot encoded and numeric columns scaled, inside a scikit-learn Pipeline.
4. **Split:** 80/20 stratified train/test split (5,625 / 1,407 rows). The preprocessing is fit on training data only, to avoid data leakage.
5. **Models:** Logistic Regression, Random Forest and Gradient Boosting (scikit-learn's `HistGradientBoostingClassifier`), all with `class_weight="balanced"`, plus an "always predict No" baseline. Models were compared with 5-fold cross-validation on the training set. The test set was used once, for the final report.

## Results

Because only 26.58% of customers churn, accuracy alone is misleading: the baseline that never predicts churn already gets 73.4% accuracy while catching zero churners.

**5-fold cross-validation (training set):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always No) | 0.734 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.751 | 0.520 | 0.793 | 0.628 | 0.845 |
| Random Forest | 0.772 | 0.553 | 0.738 | 0.632 | 0.843 |
| Gradient Boosting | 0.755 | 0.525 | 0.803 | 0.635 | 0.847 |

**Final test set (1,407 customers, 374 churners), Gradient Boosting:**

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.733 | 0.499 | 0.813 | 0.619 | 0.840 |

Confusion matrix: TN = 728, FP = 305, FN = 70, TP = 304. The model finds about 81% of the churners, but about half of the customers it flags do not churn.

I picked Gradient Boosting from the cross-validation numbers. The three models are within about 0.01 of each other, so the choice is not a strong one.

**Risk bands on the test set** (cutoffs 0.30 and 0.60 were chosen before looking at these results and not tuned):

| Risk band | Customers | Actual churn rate |
|---|---|---|
| Low (< 0.30) | 607 | 5.6% |
| Medium (0.30 - 0.60) | 308 | 22.4% |
| High (>= 0.60) | 492 | 55.1% |

## Patterns in the data (associations, not causes)

Higher churn rates were seen among month-to-month contracts (42.7% vs 2.9% for two-year), customers in their first year (47.7% vs 9.5% after 49+ months), fiber optic internet (41.9%) and electronic-check payers (45.3%). These are descriptive; the data does not show that any of these *cause* churn.

## Limitations

- The data is a single, fictional, static snapshot. There is no time component, so the model has not been tested on future customers.
- The risk score is **not a calibrated probability**. `class_weight="balanced"` pushes scores up: the average score on the test set was 41.5% while the real churn rate was 26.58%. Use it to rank customers, not to claim "x% will leave".
- Precision is about 0.50, so acting on every flagged customer means many unnecessary retention offers. Whether that is acceptable depends on business costs, which this project does not model.
- The test set has only 374 churners, so the metrics have a fair amount of noise. No hyperparameter tuning was done.
- Dropping `gender` and `TotalCharges` was my judgement and I did not test the alternatives. `SeniorCitizen` is used as a feature; in a real setting that would need a fairness and legal review.

## Run it yourself

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install matplotlib seaborn

# after downloading the dataset (see above)
python clean_data.py
python eda.py
python prepare_data.py
python train_models.py
python save_model.py
streamlit run app.py
```

## Files

- `churn_utils.py`: shared feature and preprocessing code (used by training and the app)
- `clean_data.py`, `eda.py`, `prepare_data.py`, `train_models.py`, `save_model.py`: pipeline steps
- `check_data.py`, `check_bands.py`: sanity-check scripts
- `app.py`: Streamlit app
- `models/`: saved model and result tables
- `images/`: EDA charts and app screenshots

Built with Python, pandas, scikit-learn and Streamlit.