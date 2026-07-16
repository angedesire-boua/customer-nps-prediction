## Model performance and explainability dashboard

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import APP_ICON, APP_TITLE, CLASS_ORDER, METADATA_PATH, MODEL_PATH, STYLE_PATH
from app.components.data import load_metadata, load_model
from app.components.ui import (
    display_footer,
    display_kpi_card,
    display_page_header,
    display_pipeline,
    display_sidebar_branding,
    load_css,
)

st.set_page_config(
    page_title=f"Model Insights | {APP_TITLE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css(STYLE_PATH)

try:
    model = load_model(MODEL_PATH)
    metadata = load_metadata(METADATA_PATH)
except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()

if not metadata:
    st.error("Model metadata is unavailable. Re-export it from 04_modeling.ipynb.")
    st.stop()


def get_metric(name: str, fallback: float = 0.0) -> float:
    return float(metadata.get("metrics", {}).get(name, fallback))


def create_confusion_matrix_figure(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    figure = px.imshow(
        np.asarray(matrix),
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    figure.update_layout(
        title="Confusion Matrix — Random Forest",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        coloraxis_showscale=False,
        height=500,
        margin=dict(l=30, r=30, t=70, b=30),
    )
    return figure


def create_horizontal_bar(
    dataframe: pd.DataFrame,
    feature_column: str,
    value_column: str,
    title: str,
    top_n: int = 15,
) -> go.Figure:
    chart_data = dataframe.head(top_n).sort_values(value_column, ascending=True)
    figure = px.bar(
        chart_data,
        x=value_column,
        y=feature_column,
        orientation="h",
        title=title,
        text=value_column,
    )
    figure.update_traces(marker_color="#2563EB", texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        xaxis_title="Importance",
        yaxis_title="",
        height=520,
        showlegend=False,
        margin=dict(l=20, r=60, t=70, b=30),
    )
    return figure

with st.sidebar:
    display_sidebar_branding(
        section_title="Model Insights",
        section_description="Review performance, explainability, error patterns and deployment limitations.",
    )
    st.divider()
    st.metric("Selected Model", metadata.get("model_name", "Random Forest"))
    st.metric("Raw Features", len(metadata.get("feature_names", [])))
    st.metric("Transformed Features", len(metadata.get("transformed_feature_names", [])))


display_page_header(
    "Model Performance and Insights",
    "Technical evaluation, explainability and business interpretation of the final NPS prediction pipeline.",
)

st.markdown("## Executive Performance Summary")
metric_columns = st.columns(4)
with metric_columns[0]:
    display_kpi_card("Accuracy", f"{get_metric('Accuracy', 0.575):.1%}", "Overall proportion of correct predictions.", "#2563EB")
with metric_columns[1]:
    display_kpi_card("Balanced Accuracy", f"{get_metric('Balanced Accuracy', 0.395):.1%}", "Average recall across the NPS classes.", "#0F2A43")
with metric_columns[2]:
    display_kpi_card("Macro F1", f"{get_metric('Macro F1', 0.387):.1%}", "Equal-weight performance across all classes.", "#F59E0B")
with metric_columns[3]:
    display_kpi_card("Detractor Recall", f"{get_metric('Detractor Recall', 0.871):.1%}", "Share of Detractors correctly identified.", "#DC3545")

with st.container(border=True):
    st.markdown("### Primary Business Interpretation")
    st.write(
        "The Random Forest identifies Detractors effectively, but Passive and Promoter customers remain difficult to distinguish."
    )
    st.info(
        "Use the model primarily as a customer-prioritization tool rather than a fully automated three-class decision system."
    )

st.markdown("## Model Benchmark")
benchmark_records = metadata.get("benchmark_results", [])
if benchmark_records:
    benchmark = pd.DataFrame(benchmark_records).sort_values("Macro F1", ascending=False).reset_index(drop=True)
    chart_column, table_column = st.columns([1.2, 1])
    with chart_column:
        figure = px.bar(
            benchmark,
            x="Macro F1",
            y="Model",
            orientation="h",
            text="Macro F1",
            title="Initial Model Comparison",
        )
        figure.update_traces(marker_color="#2563EB", texttemplate="%{text:.3f}", textposition="outside")
        figure.update_layout(
            yaxis_categoryorder="total ascending",
            xaxis_title="Macro F1",
            yaxis_title="",
            height=430,
            showlegend=False,
            margin=dict(l=20, r=60, t=70, b=30),
        )
        st.plotly_chart(figure, use_container_width=True)
    with table_column:
        columns = [
            column
            for column in ["Model", "Accuracy", "Balanced Accuracy", "Macro F1", "Cohen Kappa", "Training Time (s)"]
            if column in benchmark.columns
        ]
        display_benchmark = benchmark[columns].copy()
        numeric_columns = display_benchmark.select_dtypes(include="number").columns
        display_benchmark[numeric_columns] = display_benchmark[numeric_columns].round(3)
        st.markdown("### Benchmark Results")
        st.dataframe(display_benchmark, use_container_width=True, hide_index=True)
        st.caption("Models are ranked using Macro F1 to give equal importance to all NPS categories.")
else:
    st.warning("Benchmark results are unavailable in the metadata.")

st.markdown("## Detailed Evaluation")
confusion = metadata.get("confusion_matrix", [])
if confusion:
    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(
            create_confusion_matrix_figure(confusion, metadata.get("class_order", CLASS_ORDER)),
            use_container_width=True,
        )
    with right:
        st.markdown("### Class-Level Performance")
        class_performance = pd.DataFrame(
            {
                "NPS Category": ["Detractor", "Passive", "Promoter"],
                "Precision": ["63.0%", "35.0%", "33.0%"],
                "Recall": ["87.0%", "17.0%", "15.0%"],
                "F1 Score": ["73.0%", "23.0%", "20.0%"],
                "Support": [124, 54, 34],
            }
        )
        st.dataframe(class_performance, use_container_width=True, hide_index=True)
        st.error("Passive and Promoter recall remain below 20%, limiting balanced prediction.")
        st.success("Detractor recall reaches approximately 87%, supporting proactive retention use cases.")
else:
    st.warning("Confusion matrix data is unavailable.")

st.markdown("## Global Model Explainability")
global_records = metadata.get("global_shap_importance", [])
detractor_records = metadata.get("detractor_shap_importance", [])
forest_records = metadata.get("feature_importance", [])

global_tab, detractor_tab, forest_tab = st.tabs(
    ["Global SHAP Importance", "Detractor Drivers", "Random Forest Importance"]
)
with global_tab:
    if global_records:
        st.plotly_chart(
            create_horizontal_bar(pd.DataFrame(global_records), "Feature", "Mean Absolute SHAP", "Global SHAP Feature Importance"),
            use_container_width=True,
        )
        st.caption("Mean absolute SHAP values measure average impact across all NPS classes.")
    else:
        st.warning("Global SHAP importance is unavailable.")
with detractor_tab:
    if detractor_records:
        st.plotly_chart(
            create_horizontal_bar(pd.DataFrame(detractor_records), "Feature", "Mean Absolute SHAP", "Top Drivers of Detractor Predictions"),
            use_container_width=True,
        )
        with st.container(border=True):
            st.markdown("### Main Detractor Signals")
            st.markdown(
                """
                - Month-to-Month contracts are the strongest signal.
                - Short tenure increases risk.
                - Higher monthly charges can reduce perceived value.
                - Service adoption and Online Security influence predictions.
                - Referral behaviour adds an engagement signal.
                """
            )
    else:
        st.warning("Detractor SHAP drivers are unavailable.")
with forest_tab:
    if forest_records:
        st.plotly_chart(
            create_horizontal_bar(pd.DataFrame(forest_records), "Feature", "Importance", "Random Forest Feature Importance"),
            use_container_width=True,
        )
        st.caption("Impurity-based importance may favor continuous or high-cardinality variables.")
    else:
        st.warning("Random Forest feature importance is unavailable.")

st.markdown("## Modelling Methodology")
steps = [
    ("Respondent Simulation", "15% of customers were treated as survey respondents."),
    ("Silent Population", "85% were excluded from training and scored later."),
    ("Preprocessing", "Imputation, scaling and encoding were applied in one pipeline."),
    ("Model Selection", "Random Forest achieved the strongest initial Macro F1."),
]
for column, (title, description) in zip(st.columns(4), steps):
    with column:
        with st.container(border=True):
            st.markdown(f"### {title}")
            st.write(description)

st.markdown("## End-to-End Prediction Pipeline")
display_pipeline()

st.markdown("## Limitations and Responsible Use")
left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("### Current Limitations")
        st.markdown(
            """
            - The supervised training sample contains approximately 844 customers.
            - The NPS target is derived from a 1–5 satisfaction scale.
            - Passive and Promoter profiles strongly overlap.
            - Outputs represent associations rather than causal relationships.
            - Population may act as a geographic proxy and should be monitored.
            """
        )
with right:
    with st.container(border=True):
        st.markdown("### Recommended Improvements")
        st.markdown(
            """
            - Tune class weights and decision thresholds.
            - Evaluate CatBoost and ordinal classifiers.
            - Calibrate predicted probabilities.
            - Assess error rates across customer groups.
            - Collect additional survey responses.
            - Monitor drift and retrain the model.
            """
        )

st.warning(
    "Predictions should support human decision-making and must not be used as the sole basis for adverse customer treatment."
)
display_footer()