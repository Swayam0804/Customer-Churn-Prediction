# Customer Churn Prediction

A machine learning pipeline to predict telecom customer churn, with a focus on recall for the minority class (customers who churn).

📓 [View the original Random Forest analysis on Kaggle](https://www.kaggle.com/code/swyamsreepatra/telcocustomerchurn)

---

## Problem Statement

Customer churn — when customers stop using a service — directly impacts revenue. Retaining an existing customer costs significantly less than acquiring a new one. This project builds a classification model to identify at-risk customers before they churn, enabling proactive retention strategies.

---

## Dataset

- **Source:** IBM Telco Customer Churn Dataset (via Kaggle)
- **Size:** ~7,000 rows, 20 features
- **Target:** `Churn` (Yes / No) — ~27% positive class (imbalanced)

---

## Pipeline

```
Raw Data → Cleaning → EDA → Encoding → Train/Test Split → SMOTE → Random Forest baseline → Evaluation → CV → Model comparison → Threshold selection → Final test
```

### Key decisions and why

| Step           | Decision                                          | Reason                                                                         |
|----------------|---------------------------------------------------|--------------------------------------------------------------------------------|
| Missing values | Dropped 11 blank `TotalCharges` rows              | < 0.2% of data — negligible loss                                               |
| Encoding       | LabelEncoder for binary cols, One-Hot for nominal | Avoids false ordinal relationships in multi-class features                     |
| Split          | Stratified 75/25 **before** SMOTE                 | Prevents synthetic samples from leaking into the test set                      |
| Baseline       | Random Forest with SMOTE on training data only    | Starting point; synthetic samples never reach the test set                     |
| Final model    | Logistic Regression, no SMOTE                     | Matches the stronger alternatives in cross-validation and is easier to explain |
| Threshold      | 0.23 instead of the default 0.5                   | Highest recall that keeps cross-validated precision at 0.50 or above           |
| Validation     | Stratified 5-fold CV inside `ImbPipeline`         | SMOTE applied per fold — prevents data leakage across CV splits                |

---

## Results

Held-out test set (1,758 customers, 467 of whom churned):

| Metric (churned class) | Random Forest + SMOTE at 0.5 | Logistic Regression at 0.23 |
|------------------------|------------------------------|-----------------------------|
| **Recall**             | 0.60                         | **0.84**                    |
| **Precision**          | 0.57                         | 0.49                        |
| **F1**                 | 0.59                         | 0.61                        |
| **AUC Score**          | 0.808                        | 0.840                       |
| Churners found         | 280 of 467                   | 391 of 467                  |
| False alarms           | 209                          | 415                         |

- The final model finds 111 more churners, at the cost of 206 more false alarms. Overall accuracy drops from 0.77 to 0.72.
- The model and threshold were chosen with 5-fold cross-validation on the training data, where the final model reached 0.84 recall at 0.50 precision.
- Lowering the threshold matters most: in cross-validation, the Random Forest alone goes from 0.59 to 0.76 recall under the same rule.
- Recall is prioritized because a missed churner is assumed to cost more than a false alarm. Raise `MIN_PRECISION` in the notebook if contacting customers is expensive.
- Customers on **month-to-month contracts** with **short tenure** and **high monthly charges** are most at risk

### Precision-Recall Trade-off

![Precision-Recall Trade-off](plots/precision_recall.png)

### Feature Importance (Random Forest baseline)

![Feature Importance](plots/feature_importance.png)

### ROC-AUC Curve (Random Forest baseline)

![ROC Curve](plots/roc_curve.png)

---

## Project Structure

```
churn/data.py             Load and check the customer data
churn/model.py            Model pipeline and threshold selection
churn/train.py            Train, evaluate and save the model
churn/predict.py          Score customers with the saved model
tests/                    Tests
telcocustomerchurn.ipynb  Full analysis
```

---

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression, Random Forest, Gradient Boosting, StratifiedKFold, cross-validation)
- Imbalanced-learn (SMOTE, ImbPipeline)
- Matplotlib, Seaborn

---

## How to Run

1. Clone the repository:
```sh
git clone https://github.com/Swayam0804/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

2. Create and activate a virtual environment (tested with Python 3.13).

Windows (Command Prompt):
```bat
python -m venv .venv
.venv\Scripts\activate
```

macOS or Linux:
```sh
python3 -m venv .venv
source .venv/bin/activate
```

Then install the dependencies:
```sh
python -m pip install -r requirements.txt
```

3. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) into a `data/` folder, or fetch IBM's copy without a Kaggle account:
```sh
mkdir data
curl -L -o data/WA_Fn-UseC_-Telco-Customer-Churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

4. Run the notebook:
```sh
jupyter notebook telcocustomerchurn.ipynb
```

5. Or train and predict from the command line:
```sh
python -m churn.train
python -m churn.predict customers.csv
```

`churn.train` prints the held-out results above and saves the model with its threshold to `models/churn_model.joblib`. `churn.predict` reads a CSV with the same columns as the dataset (`Churn` is not needed) and writes each customer's churn probability and a Yes/No flag to `predictions.csv`. Use `--min-precision` with `churn.train` to change the balance between recall and false alarms.

6. Run the tests, which do not need the dataset:
```sh
python -m pytest
```

The results above use the pinned versions. Other versions can shift them slightly.

The earlier Random Forest version is on Kaggle: [https://www.kaggle.com/code/swyamsreepatra/telcocustomerchurn](https://www.kaggle.com/code/swyamsreepatra/telcocustomerchurn)
