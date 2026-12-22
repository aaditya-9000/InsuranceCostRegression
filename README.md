# 🏥 Medical Insurance Cost Regression Analysis

An end to end regression study in Python evaluating linear, tree ensemble, and two stage hybrid models to predict individual medical insurance charges.

## 📌 Project Overview

This project compares a standalone Random Forest model, a baseline Linear Regression model, and an Out of Fold (OOF) Random Forest plus Linear second stage hybrid model on the medical insurance dataset (`insurance.csv`). It also includes feature importance analysis using permutation importance and a feature dropping check to evaluate whether weak predictors add incremental predictive value.

## 🛠️ Technical Stack & Libraries

* **Language**: Python
* **Core Packages**: `pandas`, `numpy`, `scikit-learn`
* **Modeling & Evaluation**: Linear Regression, Random Forest Regressor, Out of Fold (OOF) Stacking / Hybrid Second Stage, Permutation Importance, Feature Dropping Check, Test R2 and Test RMSE

## 📊 Methodology & Workflow

The notebook is organized into six main sections:

1. **Data Loading and Inspection**: Load the dataset, inspect structure and summary statistics, and check data quality.
2. **Feature Encoding and Train Test Split**: Encode categorical features and split the data into training and held out test sets.
3. **Model 1: Standalone Random Forest**: Train and evaluate a standalone Random Forest regressor on the test set.
4. **Model 2: Linear Model**: Fit and evaluate a baseline Linear Regression model on the test set.
5. **Model 3: Out of Fold RF + Linear Hybrid Model**: Generate out of fold Random Forest predictions, fit a linear second stage model, inspect permutation feature importance, and run a check dropping `children` and `is_male`.
6. **Final Model Comparison**: Compare out of sample test performance across models side by side.

## 🚀 Results Summary

Out of sample evaluation on the held out test set:

| Model | Test R2 | Test RMSE |
| :--- | :---: | :---: |
| Standalone Random Forest | 0.8885 | 3,823.55 |
| Linear Regression | 0.8141 | 4,936.38 |
| OOF RF + Linear Hybrid (All Features) | 0.9002 | 3,616.49 |
| OOF RF + Linear Hybrid (Reduced: excl. `children`, `is_male`) | 0.9014 | 3,595.91 |

### Key Findings

* **Strongest Overall Accuracy**: The OOF RF + Linear Hybrid model achieves the best test performance with a Test R2 of **0.9002** and Test RMSE of **3,616.49**, edging out the standalone Random Forest and substantially improving upon baseline Linear Regression.
* **Key Drivers & Feature Importance**: Smoking, age, and BMI consistently stand out as major drivers of medical insurance charges across models, while permutation importance shows `rf_oof_pred` carries the largest impact on test RMSE followed by `is_smoker`, with `children` and `is_male` contributing negligible gains.
* **Dropping Weak Predictors**: Dropping `children` and `is_male` maintains strong test performance (Test R2 of **0.9014** and Test RMSE of **3,595.91** compared to **0.9002** and **3,616.49** with all columns kept).
* **Model Architecture**: Combining out of fold Random Forest predictions with a linear second stage captures non linear patterns and interaction effects while preserving strong generalization across held out data.
