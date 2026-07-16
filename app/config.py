## Application configuration

from pathlib import Path


## Project paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_nps_pipeline.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_nps_metadata.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telco_analytical_dataset.csv"
)

SCORING_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "silent_customer_nps_predictions.csv"
)

STYLE_PATH = (
    APP_DIR
    / "assets"
    / "styles.css"
)


## Application settings
APP_TITLE = "Telecom NPS Intelligence"
APP_ICON = "📊"

CLASS_ORDER = [
    "Detractor",
    "Passive",
    "Promoter"
]

CLASS_COLORS = {
    "Detractor": "#DC3545",
    "Passive": "#F59E0B",
    "Promoter": "#16A34A"
}

CLASS_MESSAGES = {
    "Detractor": (
        "High dissatisfaction risk — proactive retention "
        "action is recommended."
    ),
    "Passive": (
        "Moderate engagement — reinforce perceived value "
        "and service benefits."
    ),
    "Promoter": (
        "High satisfaction potential — suitable for advocacy "
        "and referral initiatives."
    )
}


## Leakage and excluded variables
EXCLUDED_FEATURES = [
    "Customer ID",
    "Satisfaction Score",
    "NPS Category",
    "Customer Status",
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "Churn Category",
    "Churn Reason",
    "Quarter_x",
    "Quarter_y",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Latitude",
    "Longitude",
    "Lat Long"
]


## Feature groups used by the manual form
FEATURE_GROUPS = {
    "Customer Profile": [
        "Gender",
        "Age",
        "Under 30",
        "Senior Citizen",
        "Married",
        "Dependents",
        "Number of Dependents"
    ],
    "Engagement": [
        "Referred a Friend",
        "Number of Referrals",
        "Tenure in Months",
        "Offer"
    ],
    "Connectivity and Services": [
        "Phone Service",
        "Avg Monthly Long Distance Charges",
        "Multiple Lines",
        "Internet Service",
        "Internet Type",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support"
    ],
    "Entertainment and Usage": [
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Avg Monthly GB Download"
    ],
    "Contract and Billing": [
        "Contract",
        "Paperless Billing",
        "Payment Method",
        "Monthly Charge"
    ],
    "Financial Value": [
        "Total Charges",
        "Total Refunds",
        "Total Extra Data Charges",
        "Total Long Distance Charges",
        "Total Revenue",
        "CLTV",
        "Population"
    ]
}