<div align="center">

# 📊 Customer NPS Prediction for a Telecom Operator

### End-to-End Machine Learning Pipeline for Predicting Customer Satisfaction

<p>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-00A86B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</p>

*A complete end-to-end Data Science solution developed as part of the **Artefact Junior Data Scientist Technical Assessment**, combining predictive modeling, explainable AI and an interactive Streamlit application to anticipate customer satisfaction.*

</div>

---
# 🖥️ Dashboard Preview

<p align="center">

<img src="figures/dashboard_overview.png" width="95%">

</p>

The dashboard provides business users with a complete overview of the project, including the business objective, model performance, prediction workflow and key customer satisfaction drivers.

It serves as the entry point of the Streamlit application and summarizes the complete Machine Learning solution in a single interface.

---
# 🚀 Project Overview

Customer satisfaction is one of the strongest indicators of customer loyalty in the telecommunications industry. Unfortunately, only a small proportion of customers respond to satisfaction surveys, leaving organizations with limited visibility into the experience of most of their customer base.

This project addresses that challenge by developing an **end-to-end Machine Learning solution** capable of predicting the **Net Promoter Score (NPS)** category of telecom customers **before** they complete a survey.

Rather than focusing solely on predictive performance, the project demonstrates the complete lifecycle of a production-oriented Data Science solution—from business understanding and data preparation to explainable AI and deployment through an interactive Streamlit application.

The solution enables telecom operators to:

- 🔴 Identify customers at high risk of becoming Detractors
- 📈 Prioritize retention campaigns
- 🧠 Understand the key drivers of customer satisfaction
- 💼 Support data-driven business decisions
- 🚀 Move from reactive to proactive customer experience management

---

# ⭐ Key Features

- ✅ End-to-End Data Science Workflow
- ✅ Business-Oriented Machine Learning Solution
- ✅ Random Forest Classification Pipeline
- ✅ Automated Data Preprocessing
- ✅ Explainable AI using SHAP
- ✅ Interactive Streamlit Application
- ✅ Individual Customer Prediction
- ✅ Batch Portfolio Scoring
- ✅ Business Recommendations
- ✅ Production-Ready Project Structure

---
# 🏢 Business Context

In the telecommunications industry, customer satisfaction is a critical driver of customer loyalty, revenue growth, and long-term profitability. Companies routinely collect feedback through customer satisfaction surveys, but only a small fraction of customers actually respond.

This creates a significant challenge:

> **How can a telecom operator understand the satisfaction of customers who never answer surveys?**

Without this information, customer experience teams struggle to:

- identify dissatisfied customers before they churn;
- prioritize retention campaigns;
- allocate customer support resources efficiently;
- understand the main drivers of dissatisfaction.

This project addresses these challenges by leveraging Machine Learning to estimate the **Net Promoter Score (NPS)** category of customers using operational data already available within the company.

Instead of waiting for survey responses, the proposed solution enables organizations to proactively predict customer satisfaction and take corrective actions before dissatisfaction leads to customer churn.

---

# 🎯 Project Objectives

The objective of this project is to develop an **end-to-end Machine Learning solution** capable of predicting customer satisfaction before survey completion.

More specifically, the project aims to:

- 🎯 Predict the NPS category of telecom customers
- 📊 Build a production-ready Machine Learning pipeline
- 🧹 Develop a robust data preparation workflow
- 📈 Analyze customer behaviour through EDA
- 🤖 Compare and evaluate classification models
- 🧠 Explain model predictions using SHAP
- 🌐 Deploy the solution using Streamlit
- 💼 Generate actionable business recommendations

Ultimately, the project demonstrates how Machine Learning can support proactive customer experience management and improve customer retention strategies.

---
# 📊 Dataset Overview

The project is based on the **IBM Telco Customer Churn** dataset, a widely used benchmark for customer analytics and predictive modeling.

The original dataset contains demographic information, subscribed services, billing details, contract information, customer lifetime metrics, and satisfaction-related variables.

To better reflect a production environment, several source tables were merged into a single analytical dataset before modeling.

## Dataset Summary

| Attribute | Value |
|-----------|------:|
| Industry | Telecommunications |
| Customers | 7,043 |
| Problem Type | Multiclass Classification |
| Target Variable | NPS Category |
| Source | IBM Telco Customer Churn |

The analytical dataset includes variables related to:

- Customer demographics
- Telecom subscriptions
- Internet services
- Phone services
- Contract information
- Payment methods
- Customer tenure
- Financial metrics
- Customer Lifetime Value (CLTV)

---

# 🎯 Target Definition

The prediction target was engineered from the original customer satisfaction score.

| Satisfaction Score | NPS Category |
|-------------------:|-------------|
| 1 – 3 | 🔴 Detractor |
| 4 | 🟡 Passive |
| 5 | 🟢 Promoter |

The resulting prediction task is formulated as a **multiclass classification problem**.

The business objective is to identify customers who are likely to become **Detractors**, enabling customer experience teams to proactively launch retention initiatives before dissatisfaction escalates.

---

# ⚙️ End-to-End Workflow

The project follows an end-to-end workflow inspired by the **CRISP-DM** methodology.

<p align="center">

<img src="figures/analytical_pipeline.png" width="95%">

</p>

The workflow consists of the following stages:

1. 🏢 Business Understanding
2. 📊 Data Understanding
3. 🧹 Data Preparation
4. 📈 Exploratory Data Analysis
5. 🛠 Feature Engineering
6. 🤖 Machine Learning
7. 📊 Model Evaluation
8. 🧠 Explainability (SHAP)
9. 🌐 Streamlit Deployment
10. 💼 Business Recommendations

Each stage contributes to transforming raw customer data into actionable business insights.

---

# 🧹 Data Preparation

A dedicated preprocessing workflow was developed to ensure data quality and reproducibility before model training.

The main preparation steps include:

- merging multiple source tables;
- validating customer identifiers;
- removing duplicated records;
- converting variables to appropriate data types;
- handling missing values;
- engineering the NPS target;
- separating respondents from silent customers;
- preventing target leakage;
- selecting predictive features.

To simulate a realistic business scenario:

- **15%** of customers are considered survey respondents and are used for model training.
- **85%** are treated as silent customers whose NPS category is estimated by the final model.

This strategy closely reflects how customer satisfaction prediction models are deployed in production.

---
# 📈 Exploratory Data Analysis

A comprehensive exploratory analysis was performed to better understand customer behaviour and identify the factors influencing satisfaction.

The analysis investigated:

- NPS distribution;
- demographic characteristics;
- customer tenure;
- contract types;
- internet services;
- phone services;
- billing information;
- payment methods;
- customer lifetime value.

The results revealed several important business insights:

- Contract type is one of the strongest predictors of customer satisfaction.
- Customers subscribed to Online Security and Premium Tech Support generally report higher satisfaction.
- Customer tenure is positively associated with loyalty.
- Demographic variables have relatively limited predictive power compared with service-related features.

These findings guided feature selection and model development.

---

# 🤖 Machine Learning Pipeline

The predictive model is implemented as a **Scikit-learn Pipeline**, ensuring that every preprocessing step applied during training is automatically reproduced during inference.

This approach guarantees:

- Reproducible preprocessing
- Prevention of data leakage
- Simplified deployment
- Consistent predictions
- Production-ready inference

---

## Pipeline Architecture

```mermaid
flowchart LR

A[Raw Customer Data]
--> B[Missing Value Imputation]

B
--> C[Feature Scaling]

C
--> D[Categorical Encoding]

D
--> E[Random Forest Classifier]

E
--> F[NPS Prediction]

F
--> G[Prediction Probabilities]

G
--> H[Business Recommendations]
```

---

## Final Model

After benchmarking multiple algorithms, the **Random Forest Classifier** was selected as the production model because it provides an excellent balance between:

- Predictive performance
- Robustness
- Explainability
- Resistance to overfitting
- Scalability

The complete preprocessing workflow and trained model are serialized using **Joblib**.

```text
models/
└── random_forest_nps_pipeline.joblib
```

This allows the Streamlit application to generate predictions directly without requiring any additional preprocessing.

---

# 📊 Model Evaluation

Model performance was assessed using metrics suitable for an imbalanced multiclass classification problem.

## Evaluation Metrics

- Accuracy
- Balanced Accuracy
- Macro F1-score
- Precision
- Recall
- Confusion Matrix
- Classification Report

The primary business objective is to maximize the identification of **Detractors**, making **Recall** a particularly important metric.

---

## Executive Performance Summary

<p align="center">
<img src="figures/Executive Performance Summary.png" width="95%">
</p>

---

## Model Benchmark

Several algorithms were evaluated before selecting the final production model.

<p align="center">
<img src="figures/model_benchmark.png" width="95%">
</p>

Random Forest achieved the best balance between predictive performance and robustness, making it the preferred choice for deployment.

---

## Confusion Matrix

<p align="center">
<img src="figures/confusion_matrix.png" width="90%">
</p>

The confusion matrix provides a detailed overview of the model's prediction performance across all NPS categories.

---

## Modelling Methodology

<p align="center">
<img src="figures/modelling_methodology.png" width="95%">
</p>

The application also documents the modelling methodology, limitations, and responsible use of the predictive model.

---

# 🧠 Explainable AI

Understanding **why** a prediction is made is as important as the prediction itself.

To improve transparency and support business decision-making, the project integrates **SHAP (SHapley Additive exPlanations)**.

SHAP provides both global and local explanations, helping business users understand the factors influencing customer satisfaction.

---

## Global Explainability

<p align="center">
<img src="figures/shap_global.png" width="95%">
</p>

Global SHAP analysis identifies the variables with the greatest influence on the model.

The most influential features include:

- Contract
- Tenure
- Monthly Charges
- Customer Lifetime Value
- Online Security
- Payment Method
- Total Revenue

---

## Local Explainability

<p align="center">
<img src="figures/local_shap_explainability.png" width="95%">
</p>

For each individual prediction, SHAP highlights the variables that contributed most to the predicted NPS category.

This enables business users to better understand customer behavior and take targeted retention actions.

---

# 🖥️ Streamlit Application

To make the predictive model accessible to non-technical users, the solution has been deployed as a professional multi-page **Streamlit application**.

The application enables customer experience teams to interact with the model through an intuitive interface.

---

## 🏠 Executive Dashboard

<p align="center">
<img src="figures/dashboard_overview.png" width="95%">
</p>

The dashboard summarizes:

- Business objective
- Project workflow
- Model performance
- Key customer satisfaction drivers

---

## 👤 Individual Customer Prediction

<p align="center">
<img src="figures/individual_prediction_form.png" width="95%">
</p>

Users can manually enter customer information and instantly obtain an NPS prediction.

Prediction results include:

- Predicted NPS category
- Prediction probabilities
- Customer profile summary
- Recommended business actions

<p align="center">
<img src="figures/prediction_results.png" width="95%">
</p>

---

## 📂 Batch Prediction

The application also supports portfolio-level scoring by uploading CSV datasets.

<p align="center">
<img src="figures/batch_prediction.png" width="95%">
</p>

Before prediction, uploaded datasets are automatically validated.

<p align="center">
<img src="figures/dataset_validation.png" width="95%">
</p>

Prediction results include:

- Customer-level predictions
- Probability scores
- Portfolio overview
- Downloadable results

<p align="center">
<img src="figures/batch_results.png" width="95%">
</p>

---

## 📈 Business Insights

The application also provides decision-support dashboards designed for business users.

These dashboards include:

- Executive Performance Summary
- Model Benchmark
- Confusion Matrix
- SHAP Explainability
- Recommended Actions

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/angedesire-boua/customer-nps-prediction.git
cd customer-nps-prediction
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Launch the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

---

# 🛠️ Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Plotly |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |

---
# 📂 Repository Structure

```text
customer-nps-prediction/
│
├── app/
│   ├── assets/
│   ├── components/
│   ├── pages/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   ├── external/
│   └── processed/
│
├── figures/
├── models/
├── notebooks/
├── reports/
├── src/
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# 🔮 Future Improvements

Potential future enhancements include:

- Hyperparameter optimization with Optuna
- Comparison with XGBoost, LightGBM and CatBoost
- Model calibration
- Data drift monitoring
- MLflow experiment tracking
- Docker containerization
- REST API deployment using FastAPI
- CI/CD with GitHub Actions
- Cloud deployment (Azure, AWS or GCP)

---

# 👨‍💻 Author

## Ange Désiré Boua

**Master 2 Student in Big Data & Artificial Intelligence**

Passionate about Machine Learning, Explainable AI, Business Analytics and Data Science.

### Connect with me

- 💼 LinkedIn: https://www.linkedin.com/in/ange-désiré-boua-661074274
- 🐙 GitHub: https://github.com/angedesire-boua
- 📧 Email: angedesireboua@gmail.com

---

<div align="center">

### ⭐ If you found this project useful, consider giving it a star!

**Thank you for visiting this repository.**

</div>



