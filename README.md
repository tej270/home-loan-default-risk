# Home Loan Default Risk (PRCP-1006)

Predicts which loan applicants are likely to default and identifies the factors and risk segments behind it.

## Dataset
Home Credit data: 307,511 applications and 122 columns in the main table, plus bureau, installment and previous-application tables (`bureau_balance`, `POS_CASH_balance` and `credit_card_balance` were not used). Only 8.1% of applicants default, so the data is heavily imbalanced.
Download: https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1006-HomeLoanDef.zip
The CSV files are not included in this repository because of their size. Extract them into the same folder as the notebook.

## Approach
- Cleaned data quirks (a `DAYS_EMPLOYED` placeholder, missing values, rare categories) and engineered ratio features
- Aggregated three supporting tables to one row per applicant
- Stratified 5-fold cross-validation, scored with ROC-AUC and PR-AUC instead of accuracy
- Tuned XGBoost, compared with Logistic Regression and Random Forest
- Chose thresholds on training data and applied them once to a held-out test set

## Results
| Model | CV ROC-AUC |
|---|---|
| XGBoost (tuned) | 0.775 (gender excluded) |
| Logistic Regression | 0.762 |
| Random Forest | 0.760 |

- Test ROC-AUC 0.780 (95% CI 0.773-0.787), well calibrated: observed default rises from 1.4% to 22.6% across risk bands
- External credit scores and loan affordability drive predictions most

## Limitations
Preliminary result: no external or time-based validation, assumed cost ratios, three tables unused, and proxies for gender remain in the features. Precision is modest (18-38% at the cost-optimal thresholds), so the model suits ranking applicants rather than automatic rejection.

## How to run
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook
Open `PRCP-1006-HomeLoanDef.ipynb` and make sure the CSV files are in the same folder.
