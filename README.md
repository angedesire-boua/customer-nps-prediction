# Customer NPS Prediction for a Telecom Operator

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Project Overview

This project was developed as part of a Data Science technical assessment.

The objective is to predict the Net Promoter Score category of telecom customers before they answer a satisfaction survey.

Customers are classified into three categories:

- **Detractor**
- **Passive**
- **Promoter**

The solution combines data preparation, exploratory data analysis, machine learning, model explainability, business recommendations, and a Streamlit application.

---

## Business Problem

Telecom operators generally collect satisfaction feedback from only a limited proportion of their customers.

The main objective of this project is to use the available information from survey respondents to train a machine learning model capable of estimating the NPS category of silent customers.

This allows the operator to:

- identify customers at high risk of being detractors;
- prioritize retention actions;
- understand the main drivers of dissatisfaction;
- improve customer experience;
- support proactive marketing and customer-care strategies.

---

## Target Definition

The NPS category was created from the customer satisfaction score using the following mapping:

| Satisfaction score | NPS category |
|---:|---|
| 1, 2 or 3 | Detractor |
| 4 | Passive |
| 5 | Promoter |

The target is therefore a multiclass classification problem.

---

## Dataset

The project uses the IBM Telco Customer Churn dataset.

The raw tables were merged using the customer identifier to produce a consolidated analytical dataset.

The final dataset contains customer information related to:

- demographics;
- subscriptions;
- internet and phone services;
- contract characteristics;
- billing and payment methods;
- tenure and financial value;
- churn and satisfaction information.

> Raw and processed data are included only when their redistribution is permitted.

---

## Project Methodology

The project follows the main stages of a standard Data Science workflow:

1. Data understanding
2. Business understanding
3. Data preparation
4. Exploratory data analysis
5. Feature selection
6. Model training and evaluation
7. Model explainability
8. Prediction of silent customers
9. Streamlit application development
10. Business recommendations

---

## Data Preparation

The main preparation steps include:

- merging the source tables;
- checking the consistency of customer identifiers;
- removing duplicates;
- converting data types;
- handling missing values;
- separating survey respondents and silent customers;
- excluding variables unavailable before the survey response;
- preventing target leakage;
- creating a feature-selection matrix;
- constructing the NPS target.

Approximately 15% of the customers are considered survey respondents, while the remaining 85% represent silent customers to be scored by the final model.

---

## Exploratory Data Analysis

The exploratory analysis focused on:

- target distribution;
- demographic characteristics;
- customer tenure;
- contract types;
- internet and phone services;
- monthly and total charges;
- payment methods;
- customer lifetime value;
- relationships between customer characteristics and satisfaction.

The analysis revealed a significant class imbalance, with detractors representing the largest proportion of survey respondents.

---

## Machine Learning Pipeline

The final model is a Scikit-learn pipeline containing:

### Numerical preprocessing

- median imputation;
- feature standardization.

### Categorical preprocessing

- most-frequent-value imputation;
- one-hot encoding.

### Classification model

- Random Forest Classifier.

The complete preprocessing and prediction workflow is saved as:

```text
models/random_forest_nps_pipeline.joblib
