## Prediction utilities

from typing import Any

import numpy as np
import pandas as pd


def prepare_model_input(
    customer_data: pd.DataFrame,
    expected_features: list[str]
) -> pd.DataFrame:
    ## Validate and reorder model input

    if customer_data.empty:
        raise ValueError(
            "The customer input is empty."
        )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in customer_data.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing required features: "
            + ", ".join(missing_features)
        )

    return customer_data.loc[
        :,
        expected_features
    ].copy()


def predict_customer(
    model: Any,
    customer_data: pd.DataFrame,
    expected_features: list[str]
) -> dict[str, Any]:
    ## Generate one customer prediction

    model_input = prepare_model_input(
        customer_data=customer_data,
        expected_features=expected_features
    )

    predicted_class = model.predict(
        model_input
    )[0]

    probabilities = model.predict_proba(
        model_input
    )[0]

    probability_mapping = {
        str(class_name): float(probability)
        for class_name, probability in zip(
            model.classes_,
            probabilities
        )
    }

    confidence = float(
        np.max(probabilities)
    )

    return {
        "predicted_class": str(predicted_class),
        "probabilities": probability_mapping,
        "confidence": confidence
    }


def predict_batch(
    model: Any,
    customer_data: pd.DataFrame,
    expected_features: list[str]
) -> pd.DataFrame:
    ## Generate batch predictions

    model_input = prepare_model_input(
        customer_data=customer_data,
        expected_features=expected_features
    )

    predictions = model.predict(
        model_input
    )

    probabilities = model.predict_proba(
        model_input
    )

    result = customer_data.copy()

    result["Predicted NPS Category"] = (
        predictions
    )

    for class_index, class_name in enumerate(
        model.classes_
    ):
        result[
            f"Probability_{class_name}"
        ] = probabilities[:, class_index]

    result["Prediction Confidence"] = (
        np.max(
            probabilities,
            axis=1
        )
    )

    return result


def get_risk_level(
    detractor_probability: float
) -> str:
    ## Convert Detractor probability into business risk

    if detractor_probability >= 0.60:
        return "High"

    if detractor_probability >= 0.35:
        return "Moderate"

    return "Low"