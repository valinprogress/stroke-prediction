# Decisions Log

This document collects the main technical decisions I made during the project, and the reasons behind them.  
Since I am still learning, I try to write down why I chose something, so I can review it later.

---

## 1. Focus on Recall
Because this is a medical diagnosis, False Negatives are more dangerous than False Positives.  
So I decided to use $\mathbf{recall}$ as the main metric.

---

## 2. Age Stratification
I created age bins and used them for stratified sampling.  
This helps keep similar age distributions in train and test sets.

---

## 3. Preprocessing Pipeline
I used a ColumnTransformer to:
- impute missing values  
- scale numerical features  
- one‑hot encode categorical features  
- apply log transform to skewed variables  

This keeps the workflow clean and reproducible.

---

## 4. Random Forest and MLP Classifier Hyperparameter Tuning
I used GridSearchCV with a parameter grid designed to balance model complexity and training time.

---

## 5.. Threshold Tuning
I tested different probability thresholds (0.5, 0.4, 0.3, 0.2) to increase recall.
