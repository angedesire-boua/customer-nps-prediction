## SHAP explainability utilities

from typing import Any

import numpy as np
import pandas as pd
import shap
import streamlit as st


@st.cache_resource
def build_explainer(
    _classifier: Any
) -> Any:
    ## Build a cached SHAP TreeExplainer

    return shap.TreeExplainer(
        _classifier
    )


def get_feature_names(
    preprocessor: Any
) -> list[str]:
    ## Recover cleaned transformed feature names

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    cleaned_names = (
        pd.Series(feature_names)
        .str.replace(
            "numerical__",
            "",
            regex=False
        )
        .str.replace(
            "categorical__",
            "",
            regex=False
        )
        .tolist()
    )

    return cleaned_names


def explain_customer(
    model: Any,
    customer_data: pd.DataFrame,
    predicted_class: str,
    top_n: int = 8
) -> pd.DataFrame:
    ## Calculate local SHAP contributions

    if not hasattr(
        model,
        "named_steps"
    ):
        raise ValueError(
            "The loaded model is not a Scikit-learn pipeline."
        )

    if "preprocessor" not in model.named_steps:
        raise ValueError(
            "The pipeline does not contain a preprocessor."
        )

    if "classifier" not in model.named_steps:
        raise ValueError(
            "The pipeline does not contain a classifier."
        )

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    ## Transform raw customer data
    transformed_data = preprocessor.transform(
        customer_data
    )

    if hasattr(
        transformed_data,
        "toarray"
    ):
        transformed_data = (
            transformed_data.toarray()
        )

    else:
        transformed_data = np.asarray(
            transformed_data
        )

    ## Build local SHAP explanation
    explainer = build_explainer(
        classifier
    )

    shap_result = explainer(
        transformed_data
    )

    class_names = [
        str(class_name)
        for class_name in classifier.classes_
    ]

    if predicted_class not in class_names:
        raise ValueError(
            f"Unknown predicted class: {predicted_class}"
        )

    class_index = class_names.index(
        predicted_class
    )

    shap_array = np.asarray(
        shap_result.values
    )

    ## Multiclass output:
    ## observations × transformed features × classes
    if shap_array.ndim == 3:
        class_values = shap_array[
            0,
            :,
            class_index
        ]

    ## Single-output or binary structure
    elif shap_array.ndim == 2:
        class_values = shap_array[0]

    else:
        raise ValueError(
            "Unexpected SHAP output shape: "
            f"{shap_array.shape}"
        )

    feature_names = get_feature_names(
        preprocessor
    )

    if len(feature_names) != len(class_values):
        raise ValueError(
            "The number of transformed features does not "
            "match the number of SHAP contributions."
        )

    explanation = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Contribution": class_values,
        "Absolute Contribution": np.abs(
            class_values
        ),
        "Direction": np.where(
            class_values >= 0,
            f"Increases {predicted_class}",
            f"Decreases {predicted_class}"
        )
    })

    return (
        explanation
        .sort_values(
            "Absolute Contribution",
            ascending=False
        )
        .head(top_n)
        .reset_index(drop=True)
    )