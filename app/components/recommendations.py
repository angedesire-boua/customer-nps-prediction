## Business recommendation engine

from typing import Any


def generate_recommendations(
    customer: dict[str, Any],
    predicted_class: str,
    detractor_probability: float
) -> list[str]:
    ## Generate customer-level actions

    recommendations: list[str] = []

    if predicted_class == "Detractor":
        recommendations.append(
            "Prioritize the customer for a proactive "
            "retention contact."
        )

    if customer.get("Contract") == "Month-to-Month":
        recommendations.append(
            "Propose a migration to a longer-term contract "
            "with a clear value incentive."
        )

    monthly_charge = float(
        customer.get("Monthly Charge", 0) or 0
    )

    if monthly_charge >= 80:
        recommendations.append(
            "Review the perceived value of the current "
            "subscription and monthly bill."
        )

    tenure = float(
        customer.get("Tenure in Months", 0) or 0
    )

    if tenure <= 6:
        recommendations.append(
            "Trigger an early-life customer support or "
            "onboarding programme."
        )

    if customer.get("Online Security") == "No":
        recommendations.append(
            "Assess whether Online Security would provide "
            "additional value to the customer."
        )

    referrals = float(
        customer.get("Number of Referrals", 0) or 0
    )

    if (
        predicted_class == "Promoter"
        and referrals == 0
    ):
        recommendations.append(
            "Invite the customer to a referral or advocacy "
            "programme."
        )

    if predicted_class == "Passive":
        recommendations.append(
            "Reinforce product value and offer a targeted "
            "engagement incentive."
        )

    if detractor_probability >= 0.70:
        recommendations.append(
            "Escalate the customer to the high-risk "
            "retention segment."
        )

    if not recommendations:
        recommendations.append(
            "Maintain regular engagement and monitor future "
            "changes in customer behaviour."
        )

    return recommendations