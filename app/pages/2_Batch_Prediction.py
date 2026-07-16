## Batch customer NPS prediction page

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import APP_ICON, APP_TITLE, CLASS_COLORS, CLASS_ORDER, MODEL_PATH, STYLE_PATH
from app.components.data import get_expected_features, load_model, validate_input_columns
from app.components.prediction import predict_batch
from app.components.ui import (
    dataframe_to_csv,
    display_footer,
    display_page_header,
    display_sidebar_branding,
    load_css,
)

st.set_page_config(
    page_title=f"Batch Prediction | {APP_TITLE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css(STYLE_PATH)

try:
    model = load_model(MODEL_PATH)
    expected_features = get_expected_features(model)
except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()

with st.sidebar:
    display_sidebar_branding(
        section_title="Batch Prediction",
        section_description="Upload a CSV file and score multiple customers in one operation.",
    )
    st.divider()
    st.metric("Expected Features", len(expected_features))
    st.caption("Target, churn and post-survey variables must not be used as model inputs.")


display_page_header(
    "Batch NPS Prediction",
    "Score a customer portfolio, identify high-risk Detractors and export actionable predictions.",
)

with st.container(border=True):
    st.markdown("### File Requirements")
    st.write("Upload a CSV file containing the same raw features used by the modelling pipeline.")
    columns = st.columns(3)
    columns[0].metric("Required Columns", len(expected_features))
    columns[1].metric("Accepted Format", "CSV")
    columns[2].metric("Maximum Preview", "1,000 rows")
    with st.expander("View Expected Model Features"):
        st.dataframe(
            pd.DataFrame({"Expected Feature": expected_features}),
            use_container_width=True,
            hide_index=True,
        )

uploaded_file = st.file_uploader(
    "Upload Customer Data",
    type=["csv"],
    help="The uploaded file must contain every expected model feature.",
)

if uploaded_file is None:
    st.info("Upload a CSV file to start the batch scoring workflow.")
    display_footer()
    st.stop()

try:
    uploaded_data = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"Unable to read the uploaded CSV file: {error}")
    st.stop()

if uploaded_data.empty:
    st.error("The uploaded file does not contain any customer rows.")
    st.stop()

st.markdown("## Uploaded Dataset")
summary = st.columns(4)
summary[0].metric("Customers", f"{len(uploaded_data):,}")
summary[1].metric("Columns", uploaded_data.shape[1])
summary[2].metric("Missing Values", f"{int(uploaded_data.isna().sum().sum()):,}")
summary[3].metric("Duplicate Rows", f"{int(uploaded_data.duplicated().sum()):,}")

missing_features, unexpected_columns = validate_input_columns(uploaded_data, expected_features)

if missing_features:
    st.error("The uploaded file is missing required features.")
    st.dataframe(
        pd.DataFrame({"Missing Feature": missing_features}),
        use_container_width=True,
        hide_index=True,
    )
    st.stop()

if unexpected_columns:
    st.warning(
        "Unexpected columns were detected. They will be preserved in the output but ignored by the model."
    )
    with st.expander("View Unexpected Columns"):
        st.dataframe(
            pd.DataFrame({"Unexpected Column": unexpected_columns}),
            use_container_width=True,
            hide_index=True,
        )

st.success("The uploaded dataset contains all required model features.")

with st.expander("Preview Uploaded Customer Data", expanded=True):
    st.dataframe(uploaded_data.head(1000), use_container_width=True, hide_index=True)

if st.button("Run Batch Prediction", type="primary", use_container_width=True):
    try:
        with st.spinner("Scoring customers..."):
            st.session_state["batch_results"] = predict_batch(
                model,
                uploaded_data,
                expected_features,
            )
    except Exception as error:
        st.error(f"Batch prediction failed: {error}")
        st.stop()

if "batch_results" not in st.session_state:
    display_footer()
    st.stop()

batch_results = st.session_state["batch_results"]

st.divider()
st.markdown("## Batch Prediction Results")

distribution = (
    batch_results["Predicted NPS Category"]
    .value_counts()
    .reindex(CLASS_ORDER, fill_value=0)
)

result_columns = st.columns(4)
result_columns[0].metric("Scored Customers", f"{len(batch_results):,}")
result_columns[1].metric(
    "Predicted Detractors",
    f"{int(distribution['Detractor']):,}",
    delta=f"{distribution['Detractor'] / len(batch_results):.1%}",
    delta_color="inverse",
)
result_columns[2].metric(
    "Predicted Passives",
    f"{int(distribution['Passive']):,}",
    delta=f"{distribution['Passive'] / len(batch_results):.1%}",
    delta_color="off",
)
result_columns[3].metric(
    "Predicted Promoters",
    f"{int(distribution['Promoter']):,}",
    delta=f"{distribution['Promoter'] / len(batch_results):.1%}",
    delta_color="normal",
)

chart_column, risk_column = st.columns([1.2, 1])

with chart_column:
    frame = distribution.rename_axis("NPS Category").reset_index(name="Count")
    figure = px.bar(
        frame,
        x="NPS Category",
        y="Count",
        color="NPS Category",
        color_discrete_map=CLASS_COLORS,
        text="Count",
        title="Predicted NPS Distribution",
    )
    figure.update_traces(textposition="outside")
    figure.update_layout(
        showlegend=False,
        xaxis_title="",
        yaxis_title="Customers",
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(figure, use_container_width=True)

with risk_column:
    st.markdown("### Portfolio Risk Overview")
    probabilities = batch_results["Probability_Detractor"]
    high = int((probabilities >= 0.60).sum())
    moderate = int(((probabilities >= 0.35) & (probabilities < 0.60)).sum())
    low = int((probabilities < 0.35).sum())
    risk_table = pd.DataFrame(
        {
            "Risk Level": ["High", "Moderate", "Low"],
            "Customers": [high, moderate, low],
            "Percentage": [high / len(batch_results), moderate / len(batch_results), low / len(batch_results)],
        }
    )
    risk_table["Percentage"] = risk_table["Percentage"].map(lambda value: f"{value:.1%}")
    st.dataframe(risk_table, use_container_width=True, hide_index=True)
    st.caption("High-risk customers have a predicted Detractor probability of at least 60%.")

st.markdown("## Priority Detractor List")
priority = batch_results.sort_values("Probability_Detractor", ascending=False).head(50).copy()
priority_columns = [
    column
    for column in [
        "Customer ID",
        "Predicted NPS Category",
        "Probability_Detractor",
        "Probability_Passive",
        "Probability_Promoter",
        "Prediction Confidence",
        "Contract",
        "Tenure in Months",
        "Monthly Charge",
        "Online Security",
    ]
    if column in priority.columns
]
priority_display = priority[priority_columns].copy()
for column in [
    "Probability_Detractor",
    "Probability_Passive",
    "Probability_Promoter",
    "Prediction Confidence",
]:
    if column in priority_display.columns:
        priority_display[column] = priority_display[column].map(lambda value: f"{value:.1%}")

st.dataframe(priority_display, use_container_width=True, hide_index=True)

with st.expander("View Complete Scoring Results"):
    st.dataframe(batch_results, use_container_width=True, hide_index=True)

st.download_button(
    "Download Batch Predictions",
    data=dataframe_to_csv(batch_results),
    file_name="telecom_nps_batch_predictions.csv",
    mime="text/csv",
    type="primary",
    use_container_width=True,
)

display_footer()