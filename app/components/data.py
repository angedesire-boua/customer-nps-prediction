## Data and model loading utilities

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_model(model_path: Path) -> Any:
    ## Load the complete Scikit-learn pipeline

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


@st.cache_resource
def load_metadata(metadata_path: Path) -> dict:
    ## Load modelling metadata

    if not metadata_path.exists():
        return {}

    metadata = joblib.load(metadata_path)

    if not isinstance(metadata, dict):
        return {}

    return metadata


@st.cache_data
def load_dataset(data_path: Path) -> pd.DataFrame:
    ## Load analytical customer data

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {data_path}"
        )

    dataset = pd.read_csv(data_path)

    if dataset.empty:
        raise ValueError(
            "The analytical dataset is empty."
        )

    return dataset


def get_expected_features(model: Any) -> list[str]:
    ## Recover raw feature names expected by the pipeline

    preprocessor = model.named_steps.get(
        "preprocessor"
    )

    if preprocessor is None:
        raise ValueError(
            "The pipeline does not contain a preprocessor."
        )

    if hasattr(preprocessor, "feature_names_in_"):
        return list(preprocessor.feature_names_in_)

    raise ValueError(
        "Unable to recover expected model features."
    )


def validate_input_columns(
    dataframe: pd.DataFrame,
    expected_features: list[str]
) -> tuple[list[str], list[str]]:
    ## Identify missing and unexpected columns

    missing = [
        feature
        for feature in expected_features
        if feature not in dataframe.columns
    ]

    unexpected = [
        column
        for column in dataframe.columns
        if column not in expected_features
    ]

    return missing, unexpected