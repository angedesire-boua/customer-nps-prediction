## Individual customer NPS prediction page

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    APP_ICON,
    APP_TITLE,
    CLASS_COLORS,
    CLASS_MESSAGES,
    DATA_PATH,
    MODEL_PATH,
    STYLE_PATH,
)
from app.components.data import get_expected_features, load_dataset, load_model
from app.components.explainability import explain_customer
from app.components.prediction import get_risk_level, predict_customer
from app.components.recommendations import generate_recommendations
from app.components.ui import (
    display_footer,
    display_page_header,
    display_sidebar_branding,
    load_css,
    probability_chart,
)

st.set_page_config(
    page_title=f"Individual Prediction | {APP_TITLE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css(STYLE_PATH)

try:
    model = load_model(MODEL_PATH)
    dataset = load_dataset(DATA_PATH)
    expected_features = get_expected_features(model)
except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()


def safe_mode(dataframe: pd.DataFrame, feature: str, fallback: Any) -> Any:
    if feature not in dataframe.columns:
        return fallback
    values = dataframe[feature].dropna()
    return fallback if values.empty else values.mode().iloc[0]


def safe_median(dataframe: pd.DataFrame, feature: str, fallback: float) -> float:
    if feature not in dataframe.columns:
        return float(fallback)
    values = pd.to_numeric(dataframe[feature], errors="coerce").dropna()
    return float(fallback) if values.empty else float(values.median())


def get_categories(dataframe: pd.DataFrame, feature: str, fallback: list[str]) -> list[str]:
    if feature not in dataframe.columns:
        return fallback
    values = dataframe[feature].dropna().astype(str).unique().tolist()
    return sorted(values) if values else fallback


def select_index(options: list[Any], default_value: Any) -> int:
    try:
        return options.index(default_value)
    except ValueError:
        return 0


def build_manual_customer() -> dict[str, Any]:
    with st.form("manual_prediction_form", clear_on_submit=False):
        profile_tab, engagement_tab, services_tab, billing_tab, financial_tab = st.tabs(
            [
                "Customer Profile",
                "Engagement",
                "Services",
                "Billing and Usage",
                "Financial Value",
            ]
        )

        with profile_tab:
            left, right = st.columns(2)
            gender_options = get_categories(dataset, "Gender", ["Female", "Male"])
            married_options = get_categories(dataset, "Married", ["No", "Yes"])
            with left:
                gender = st.selectbox(
                    "Gender",
                    gender_options,
                    index=select_index(gender_options, safe_mode(dataset, "Gender", "Female")),
                )
                age = st.slider("Age", 18, 100, int(safe_median(dataset, "Age", 45)))
            with right:
                married = st.selectbox(
                    "Married",
                    married_options,
                    index=select_index(married_options, safe_mode(dataset, "Married", "No")),
                )
                number_of_dependents = st.number_input(
                    "Number of Dependents",
                    min_value=0,
                    max_value=20,
                    value=int(safe_median(dataset, "Number of Dependents", 0)),
                    step=1,
                )
            st.info("Under 30, Senior Citizen and Dependents are derived automatically.")

        with engagement_tab:
            left, right = st.columns(2)
            with left:
                tenure = st.slider(
                    "Tenure in Months",
                    0,
                    72,
                    int(safe_median(dataset, "Tenure in Months", 24)),
                )
                number_of_referrals = st.number_input(
                    "Number of Referrals",
                    min_value=0,
                    max_value=20,
                    value=int(safe_median(dataset, "Number of Referrals", 0)),
                    step=1,
                )
            offer_options = get_categories(
                dataset,
                "Offer",
                ["No Offer", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"],
            )
            with right:
                offer = st.selectbox(
                    "Offer",
                    offer_options,
                    index=select_index(offer_options, safe_mode(dataset, "Offer", offer_options[0])),
                )
            st.info("Referred a Friend is derived from the number of referrals.")

        with services_tab:
            left, right = st.columns(2)
            yes_no = ["No", "Yes"]
            with left:
                phone_service = st.selectbox("Phone Service", yes_no, index=1)
                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    yes_no,
                    disabled=phone_service == "No",
                )
                avg_long_distance = st.number_input(
                    "Average Monthly Long Distance Charges",
                    min_value=0.0,
                    max_value=150.0,
                    value=round(safe_median(dataset, "Avg Monthly Long Distance Charges", 20), 2),
                    step=1.0,
                    disabled=phone_service == "No",
                )
                internet_service = st.selectbox("Internet Service", yes_no, index=1)
                internet_type_options = get_categories(
                    dataset,
                    "Internet Type",
                    ["Cable", "DSL", "Fiber Optic"],
                )
                internet_type = st.selectbox(
                    "Internet Type",
                    internet_type_options,
                    index=select_index(
                        internet_type_options,
                        safe_mode(dataset, "Internet Type", internet_type_options[0]),
                    ),
                    disabled=internet_service == "No",
                )
            with right:
                online_security = st.selectbox("Online Security", yes_no, disabled=internet_service == "No")
                online_backup = st.selectbox("Online Backup", yes_no, disabled=internet_service == "No")
                device_protection = st.selectbox("Device Protection Plan", yes_no, disabled=internet_service == "No")
                premium_support = st.selectbox("Premium Tech Support", yes_no, disabled=internet_service == "No")
                streaming_tv = st.selectbox("Streaming TV", yes_no, disabled=internet_service == "No")
                streaming_movies = st.selectbox("Streaming Movies", yes_no, disabled=internet_service == "No")
                streaming_music = st.selectbox("Streaming Music", yes_no, disabled=internet_service == "No")

        with billing_tab:
            left, right = st.columns(2)
            with left:
                unlimited_data = st.selectbox("Unlimited Data", ["No", "Yes"], index=1, disabled=internet_service == "No")
                avg_gb_download = st.number_input(
                    "Average Monthly GB Download",
                    min_value=0.0,
                    max_value=500.0,
                    value=round(safe_median(dataset, "Avg Monthly GB Download", 20), 2),
                    step=1.0,
                    disabled=internet_service == "No",
                )
                contract_options = get_categories(dataset, "Contract", ["Month-to-Month", "One Year", "Two Year"])
                contract = st.selectbox("Contract", contract_options, index=select_index(contract_options, "Month-to-Month"))
            with right:
                paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"], index=1)
                payment_options = get_categories(dataset, "Payment Method", ["Bank Withdrawal", "Credit Card", "Mailed Check"])
                payment_method = st.selectbox(
                    "Payment Method",
                    payment_options,
                    index=select_index(payment_options, safe_mode(dataset, "Payment Method", payment_options[0])),
                )
                monthly_charge = st.number_input(
                    "Monthly Charge",
                    min_value=0.0,
                    max_value=250.0,
                    value=round(safe_median(dataset, "Monthly Charge", 65), 2),
                    step=1.0,
                )

        with financial_tab:
            left, right = st.columns(2)
            with left:
                total_charges = st.number_input("Total Charges", min_value=0.0, value=round(safe_median(dataset, "Total Charges", 1500), 2), step=50.0)
                total_refunds = st.number_input("Total Refunds", min_value=0.0, value=round(safe_median(dataset, "Total Refunds", 0), 2), step=1.0)
                total_extra_data = st.number_input("Total Extra Data Charges", min_value=0.0, value=round(safe_median(dataset, "Total Extra Data Charges", 0), 2), step=1.0)
                total_long_distance = st.number_input("Total Long Distance Charges", min_value=0.0, value=round(safe_median(dataset, "Total Long Distance Charges", 500), 2), step=10.0)
            with right:
                total_revenue = st.number_input("Total Revenue", min_value=0.0, value=round(safe_median(dataset, "Total Revenue", 2000), 2), step=50.0)
                cltv = st.number_input("Customer Lifetime Value", min_value=0.0, value=round(safe_median(dataset, "CLTV", 4000), 2), step=50.0)
                population = st.number_input("Local Population", min_value=0, value=int(safe_median(dataset, "Population", 25000)), step=100)

        submitted = st.form_submit_button("Predict NPS Category", type="primary", use_container_width=True)

    if not submitted:
        return {}

    if phone_service == "No":
        multiple_lines = "No"
        avg_long_distance = 0.0

    if internet_service == "No":
        internet_type = safe_mode(dataset, "Internet Type", "DSL")
        online_security = online_backup = device_protection = premium_support = "No"
        streaming_tv = streaming_movies = streaming_music = unlimited_data = "No"
        avg_gb_download = 0.0

    return {
        "Gender": gender,
        "Age": age,
        "Under 30": "Yes" if age < 30 else "No",
        "Senior Citizen": "Yes" if age >= 65 else "No",
        "Married": married,
        "Dependents": "Yes" if number_of_dependents > 0 else "No",
        "Number of Dependents": number_of_dependents,
        "Referred a Friend": "Yes" if number_of_referrals > 0 else "No",
        "Number of Referrals": number_of_referrals,
        "Tenure in Months": tenure,
        "Offer": offer,
        "Phone Service": phone_service,
        "Avg Monthly Long Distance Charges": avg_long_distance,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet_service,
        "Internet Type": internet_type,
        "Avg Monthly GB Download": avg_gb_download,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection Plan": device_protection,
        "Premium Tech Support": premium_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Streaming Music": streaming_music,
        "Unlimited Data": unlimited_data,
        "Contract": contract,
        "Paperless Billing": paperless_billing,
        "Payment Method": payment_method,
        "Monthly Charge": monthly_charge,
        "Total Charges": total_charges,
        "Total Refunds": total_refunds,
        "Total Extra Data Charges": total_extra_data,
        "Total Long Distance Charges": total_long_distance,
        "Total Revenue": total_revenue,
        "CLTV": cltv,
        "Population": population,
    }


def build_shap_chart(explanation: pd.DataFrame) -> go.Figure:
    chart_data = explanation.sort_values("Absolute Contribution", ascending=True).copy()
    colors = ["#DC3545" if value >= 0 else "#16A34A" for value in chart_data["SHAP Contribution"]]
    figure = go.Figure(
        go.Bar(
            x=chart_data["SHAP Contribution"],
            y=chart_data["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{value:+.3f}" for value in chart_data["SHAP Contribution"]],
            textposition="outside",
        )
    )
    figure.update_layout(
        title="Main Drivers of This Prediction",
        xaxis_title="SHAP Contribution",
        yaxis_title="",
        height=430,
        margin=dict(l=20, r=50, t=60, b=30),
        showlegend=False,
    )
    figure.add_vline(x=0, line_dash="dash", line_color="#667085")
    return figure

with st.sidebar:
    display_sidebar_branding(
        section_title="Individual Prediction",
        section_description="Score an existing customer or create a new customer scenario manually.",
    )
    st.divider()
    prediction_mode = st.radio("Input mode", ["Existing Customer ID", "Manual Input"])
    st.divider()
    st.caption("Only information available before the satisfaction survey is used.")


display_page_header(
    "Individual NPS Prediction",
    "Estimate the probability that a customer is a Detractor, Passive or Promoter.",
)

customer_identifier = "Manual Scenario"

if prediction_mode == "Existing Customer ID":
    st.markdown("## Select an Existing Customer")
    if "Customer ID" not in dataset.columns:
        st.error("Customer ID is not available in the dataset.")
        st.stop()
    customer_ids = dataset["Customer ID"].dropna().astype(str).sort_values().tolist()
    selected_customer_id = st.selectbox("Customer ID", customer_ids)
    selected_row = dataset.loc[dataset["Customer ID"].astype(str) == selected_customer_id].iloc[[0]]
    customer_identifier = selected_customer_id
    customer_dictionary = selected_row.loc[:, expected_features].iloc[0].to_dict()

    preview_columns = st.columns(4)
    preview_columns[0].metric("Age", int(customer_dictionary["Age"]))
    preview_columns[1].metric("Contract", str(customer_dictionary["Contract"]))
    preview_columns[2].metric("Tenure", f"{int(customer_dictionary['Tenure in Months'])} months")
    preview_columns[3].metric("Monthly Charge", f"${float(customer_dictionary['Monthly Charge']):,.2f}")

    with st.expander("View Complete Customer Profile"):
        st.dataframe(
            pd.DataFrame(customer_dictionary.items(), columns=["Feature", "Value"]),
            use_container_width=True,
            hide_index=True,
        )

    if st.button("Predict NPS Category", type="primary", use_container_width=True):
        st.session_state["individual_customer"] = customer_dictionary
        st.session_state["individual_customer_id"] = customer_identifier
else:
    st.markdown("## Create a Customer Scenario")
    customer_dictionary = build_manual_customer()
    if customer_dictionary:
        st.session_state["individual_customer"] = customer_dictionary
        st.session_state["individual_customer_id"] = customer_identifier

if "individual_customer" not in st.session_state:
    st.info("Select or create a customer, then run the prediction.")
    display_footer()
    st.stop()

customer_dictionary = st.session_state["individual_customer"]
customer_identifier = st.session_state.get("individual_customer_id", "Manual Scenario")
customer_dataframe = pd.DataFrame([customer_dictionary]).loc[:, expected_features]

try:
    result = predict_customer(model, customer_dataframe, expected_features)
except Exception as error:
    st.error(f"Prediction failed: {error}")
    st.stop()

predicted_class = result["predicted_class"]
probabilities = result["probabilities"]
confidence = result["confidence"]
detractor_probability = probabilities.get("Detractor", 0.0)
risk_level = get_risk_level(detractor_probability)

st.divider()
st.markdown("## Prediction Result")
with st.container(border=True):
    st.caption(f"Customer: {customer_identifier}")
    message = f"### {predicted_class}\n\n{CLASS_MESSAGES.get(predicted_class, '')}"
    if predicted_class == "Detractor":
        st.error(message)
    elif predicted_class == "Passive":
        st.warning(message)
    else:
        st.success(message)

result_columns = st.columns(3)
result_columns[0].metric("Predicted Class", predicted_class)
result_columns[1].metric("Prediction Confidence", f"{confidence:.1%}")
result_columns[2].metric(
    "Detractor Risk",
    risk_level,
    delta=f"{detractor_probability:.1%} probability",
    delta_color="inverse",
)

st.markdown("#### Prediction Confidence")
st.progress(min(max(confidence, 0.0), 1.0), text=f"{confidence:.1%}")

probability_column, snapshot_column = st.columns([1.2, 1])
with probability_column:
    st.plotly_chart(probability_chart(probabilities, CLASS_COLORS), use_container_width=True)
with snapshot_column:
    st.markdown("#### Customer Snapshot")
    snapshot = pd.DataFrame(
        {
            "Indicator": ["Contract", "Tenure", "Monthly Charge", "Internet Service", "Online Security", "Referrals"],
            "Value": [
                customer_dictionary.get("Contract", "Unknown"),
                f"{customer_dictionary.get('Tenure in Months', 0)} months",
                f"${float(customer_dictionary.get('Monthly Charge', 0)):,.2f}",
                customer_dictionary.get("Internet Service", "Unknown"),
                customer_dictionary.get("Online Security", "Unknown"),
                customer_dictionary.get("Number of Referrals", 0),
            ],
        }
    )
    st.dataframe(snapshot, use_container_width=True, hide_index=True)

st.markdown("## Prediction Explainability")
try:
    explanation = explain_customer(model, customer_dataframe, predicted_class, top_n=8)
    display_explanation = explanation[["Feature", "SHAP Contribution", "Direction"]].copy()
    display_explanation["SHAP Contribution"] = display_explanation["SHAP Contribution"].round(4)
    chart_column, table_column = st.columns([1.4, 1])
    with chart_column:
        st.plotly_chart(build_shap_chart(explanation), use_container_width=True)
    with table_column:
        st.markdown("#### Main Contributing Factors")
        st.dataframe(display_explanation, use_container_width=True, hide_index=True)
        st.caption(f"Positive contributions increase the predicted probability of {predicted_class}.")
except Exception as error:
    st.warning(f"Local explanation is unavailable: {error}")

st.markdown("## Recommended Actions")
recommendations = generate_recommendations(customer_dictionary, predicted_class, detractor_probability)
columns = st.columns(min(len(recommendations), 3))
for index, recommendation in enumerate(recommendations, start=1):
    with columns[(index - 1) % len(columns)]:
        with st.container(border=True):
            st.markdown(f"#### Action {index}")
            st.write(recommendation)

display_footer()