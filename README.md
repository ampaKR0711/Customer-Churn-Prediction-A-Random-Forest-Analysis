# **Customer Churn Prediction: A Random Forest Analysis**

## Project Overview
This project implements a Random Forest Classifier to predict customer churn using the Telco Customer Churn dataset. By exploring hyperparameter tuning, cross-validation, and confusion matrix analysis, the project demonstrates how to build a robust model capable of identifying customers likely to leave a service.

## Dataset Description
The model utilizes the WA_Fn-UseC-Telco-Customer-Churn.csv dataset, which includes features such as:
. Demographics: Gender, Senior Citizen status, Partner, and Dependents.
. Services: Tenure, Phone Service, Multiple Lines, Internet Service, Online Security, and Online Backup.
. Financials: Total Charges (converted to numeric).
. Target Variable: Churn (mapped to 1 for "Yes" and 0 for "No").

## Implementation Steps
. **Data Cleaning**: Removed missing values and dropped the customerID column as it is not a predictive feature.
. **Encoding**: Converted categorical features into dummy variables using pd.get_dummies.
. **Model Training**: Initialized a RandomForestClassifier with 150 estimators and a max_depth of 8 to prevent overfitting.
. **Experimentation**: Analyzed the impact of varying n_estimators (50 vs. 500) and max_depth (3, 4, 5) on model accuracy.
. **Validation**: Performed 5-Fold Cross Validation to ensure model robustness and generalizability.
. **Optimization**: Utilized GridSearchCV to find the best hyperparameters for n_estimators, max_depth, and sample split/leaf constraints.



## Model Results
The model demonstrated stable predictive performance:
. **Baseline Accuracy**: 78.82%.
. **Best CV Accuracy**: 80.60% achieved via GridSearchCV.
. **Hyperparameter Impact**: Increasing trees to 500 stabilized predictions (79.03% accuracy), while max_depth=8 was found to be the "sweet spot" to avoid underfitting or overfitting.
. **Best Parameters**: max_depth: 8, min_samples_leaf: 5, n_estimators: 150.
