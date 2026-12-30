# Customer Churn Prediction

Predicts whether a telecom customer is likely to leave, using the IBM Telco Customer Churn dataset.

## Features

- Downloads the dataset automatically if it is not present
- Handles class imbalance with SMOTE
- Compares five models and checks the best one with 5-fold cross-validation
- Shows feature importance and predicts churn for a single customer

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, Matplotlib, Seaborn

## Getting Started

```bash
git clone https://github.com/laxmimittal/Machine_Learning_Based_Customer_Churn_Detecton_Model.git
cd Machine_Learning_Based_Customer_Churn_Detecton_Model
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn requests
python cutomer_churn_prediction.py
```

## Results

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.752 | 0.822 | 0.523 | 0.717 | 0.605 |
| Decision Tree | 0.765 | 0.811 | 0.544 | 0.706 | 0.615 |
| Random Forest | 0.780 | 0.825 | 0.584 | 0.594 | 0.589 |
| Gradient Boosting | 0.769 | 0.830 | 0.555 | 0.647 | 0.598 |
| XGBoost | 0.767 | 0.827 | 0.555 | 0.612 | 0.582 |

Gradient Boosting had the best ROC-AUC (cross-validation mean 0.818). Contract type was the strongest feature in the XGBoost model.

## Author

[laxmimittal](https://github.com/laxmimittal)
