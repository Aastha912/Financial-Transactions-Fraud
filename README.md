# Financial Transaction Fraud Detection

End-to-end machine learning pipeline that classifies financial transactions as fraudulent or legitimate, handling severe class imbalance with SMOTE and comparing multiple classifiers on recall/precision trade-offs.

## Why this project

Fraud detection is a classic imbalanced-classification problem — fraud might be <[X]% of transactions, so accuracy alone is meaningless. This project focuses on getting the **evaluation metrics right** (precision/recall/ROC-AUC instead of accuracy) and demonstrates the impact of imbalance-handling techniques on model performance.

## Results

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | [0.xx] | [0.xx] | [0.xx] | [0.xx] |
| Decision Tree | [0.xx] | [0.xx] | [0.xx] | [0.xx] |

**Best model:** [Model name] — chosen because [reason, e.g. "highest recall on the fraud class, which matters more than precision here since missed fraud is costlier than a false alarm"].

Applying SMOTE improved recall on the minority (fraud) class from **[X]%% to [Y]%%**, at the cost of a **[Z]%%** drop in precision.

![Confusion Matrix](assets/confusion_matrix.png)

## Dataset

- Source: [dataset name/link, e.g. Kaggle Credit Card Fraud Detection dataset]
- Size: [X] transactions, [Y] features
- Class distribution: [X]%% fraud vs [Y]%% legitimate

## Pipeline

1. **Data cleaning** — handled missing values, encoded categorical variables, scaled features with `StandardScaler`
2. **EDA** — analyzed class distribution, feature correlations, transaction patterns
3. **Feature engineering** — selected relevant features, built binary target variable
4. **Train/test split** — stratified split to preserve class ratio
5. **Class imbalance handling** — applied SMOTE to oversample the minority class on the training set only (to avoid data leakage)
6. **Model training** — Logistic Regression, Decision Tree
7. **Evaluation** — confusion matrix, classification report, ROC-AUC

## Tech stack

Python · pandas · numpy · scikit-learn · imbalanced-learn (SMOTE) · matplotlib · seaborn

## Project structure

```
Financial-Transactions-Fraud/
├── Financial-Transactions-Fraud.ipynb   # Full analysis and modeling
├── requirements.txt                      # Dependencies
├── assets/                               # Charts/screenshots referenced in this README
└── README.md
```

## How to run

```bash
git clone https://github.com/Aastha912/Financial-Transactions-Fraud.git
cd Financial-Transactions-Fraud
pip install -r requirements.txt
jupyter notebook Financial-Transactions-Fraud.ipynb
```

## What I'd improve next

- Try XGBoost/Random Forest for comparison against the linear/tree baselines
- Cost-sensitive learning instead of SMOTE, since fraud costs aren't symmetric
- Feature importance analysis to explain what actually flags a transaction

## Author

Aastha ([GitHub](https://github.com/Aastha912))
