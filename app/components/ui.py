## Reusable user interface components

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def load_css(
    style_path: Path
) -> None:
    ## Load application CSS

    if not style_path.exists():
        st.warning(
            f"CSS file not found: {style_path}"
        )
        return

    css = style_path.read_text(
        encoding="utf-8"
    )

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )

def display_page_header(title: str, subtitle: str) -> None:
    ## Display a consistent page header
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_sidebar_branding(
    section_title: str,
    section_description: str,
) -> None:
    ## Display consistent branding in the sidebar
    st.markdown(
        """
        <div class="sidebar-logo-wrapper">
            <div class="sidebar-logo">NPS</div>
        </div>
        <div class="sidebar-brand">
            <div class="sidebar-eyebrow">Artefact Technical Challenge</div>
            <div class="sidebar-title">Customer NPS Prediction</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown(f"### {section_title}")
    st.write(section_description)


def display_footer() -> None:
    ## Display the application footer
    st.markdown(
        """
        <div class="app-footer">
            <div class="footer-title">Artefact Technical Challenge</div>
            <div class="footer-text"><strong>Author:</strong> Ange Boua</div>
            <div class="footer-text">M2 Big Data &amp; Artificial Intelligence</div>
            <div class="footer-year">2026</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_kpi_card(
    label: str,
    value: str,
    description: str = "",
    accent_color: str = "#2563EB",
) -> None:
    ## Display one custom KPI card
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {accent_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_pipeline() -> None:
    ## Display the analytical pipeline
    steps = [
        ("1", "Raw Customer Data", "Profile, usage, billing and service information."),
        ("2", "Preprocessing", "Imputation, standardization and categorical encoding."),
        ("3", "Random Forest", "Multiclass model selected during benchmarking."),
        ("4", "NPS Prediction", "Detractor, Passive or Promoter probabilities."),
        ("5", "Business Recommendation", "Retention and engagement action."),
    ]
    columns = st.columns(len(steps))
    for index, (column, step) in enumerate(zip(columns, steps)):
        number, title, description = step
        with column:
            st.markdown(
                f"""
                <div class="pipeline-card">
                    <div class="pipeline-number">{number}</div>
                    <div class="pipeline-title">{title}</div>
                    <div class="pipeline-description">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if index < len(steps) - 1:
                st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)


def probability_chart(
    probabilities: dict[str, float],
    class_colors: dict[str, str],
) -> go.Figure:
    ## Create a probability bar chart
    classes = list(probabilities)
    values = [probabilities[class_name] for class_name in classes]
    colors = [class_colors.get(class_name, "#2563EB") for class_name in classes]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=classes,
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1%}" for value in values],
            textposition="auto",
        )
    )
    figure.update_layout(
        title="Prediction Probabilities",
        xaxis_title="Probability",
        yaxis_title="",
        xaxis_tickformat=".0%",
        height=300,
        margin=dict(l=20, r=20, t=55, b=20),
        showlegend=False,
    )
    return figure


def dataframe_to_csv(dataframe: pd.DataFrame) -> bytes:
    ## Convert a dataframe into CSV bytes
    return dataframe.to_csv(index=False).encode("utf-8")