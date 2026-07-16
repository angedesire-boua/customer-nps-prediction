## Streamlit application home page

import sys
from pathlib import Path

import streamlit as st


## Make project modules importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import APP_ICON, APP_TITLE, DATA_PATH, METADATA_PATH, MODEL_PATH, STYLE_PATH
from app.components.data import load_dataset, load_metadata, load_model
from app.components.ui import (
    display_footer,
    display_kpi_card,
    display_page_header,
    display_pipeline,
    display_sidebar_branding,
    load_css,
)


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css(STYLE_PATH)

try:
    model = load_model(MODEL_PATH)
    metadata = load_metadata(METADATA_PATH)
    dataset = load_dataset(DATA_PATH)
except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()

with st.sidebar:
    display_sidebar_branding(
        section_title="Executive Overview",
        section_description=(
            "Explore the business objective, model results "
            "and main drivers of customer NPS."
        ),
    )
    st.divider()
    st.caption(
        "Use the navigation menu above to access individual prediction, "
        "batch scoring and model insights."
    )


display_page_header(
    title="Telecom NPS Intelligence",
    subtitle=(
        "A decision-support application for identifying potential "
        "Detractors, Passives and Promoters."
    ),
)

metrics = metadata.get("metrics", {})
kpi_columns = st.columns(4)

with kpi_columns[0]:
    display_kpi_card(
        "Customers",
        f"{len(dataset):,}",
        "Customers available in the analytical dataset.",
        "#2563EB",
    )
with kpi_columns[1]:
    display_kpi_card(
        "Selected Model",
        metadata.get("model_name", "Random Forest"),
        "Best initial model according to Macro F1.",
        "#0F2A43",
    )
with kpi_columns[2]:
    display_kpi_card(
        "Detractor Recall",
        f"{metrics.get('Detractor Recall', 0.871):.1%}",
        "Ability to identify potential Detractors.",
        "#DC3545",
    )
with kpi_columns[3]:
    display_kpi_card(
        "Macro F1",
        f"{metrics.get('Macro F1', 0.387):.1%}",
        "Balanced performance across all NPS categories.",
        "#F59E0B",
    )

st.markdown("## Business Objective")
st.markdown(
    """
    Only a limited proportion of customers respond to satisfaction surveys.
    This application estimates the NPS category of silent customers using
    information available before survey completion.

    The primary business objective is to identify customers with a high
    probability of becoming **Detractors** and prioritize proactive retention actions.
    """
)

st.markdown("## NPS Segments")
for column, title, description in zip(
    st.columns(3),
    ["Detractor", "Passive", "Promoter"],
    [
        "High dissatisfaction risk. Prioritize retention and service recovery.",
        "Moderate engagement. Reinforce value and targeted offers.",
        "High satisfaction potential. Activate referral and advocacy programmes.",
    ],
):
    with column:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.write(description)

st.markdown("## Main Prediction Drivers")
drivers = [
    ("Contract", "Month-to-Month contracts strongly increase Detractor risk."),
    ("Tenure", "Long-term customers generally present lower dissatisfaction risk."),
    ("Monthly Charge", "High bills can reduce perceived customer value."),
    ("Service Experience", "Internet usage, security and referrals influence predicted NPS."),
]
for column, (title, description) in zip(st.columns(4), drivers):
    with column:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.write(description)

st.markdown("## Analytical Pipeline")
display_pipeline()
display_footer()