"""Model 2.

Deductible prediction model for pharmacy claims data.
"""

import pandas as pd

# Model constants
MODEL_NAME = "model2"
YEAR_FILTER = 2024
HIGH_COST_THRESHOLD = 500
HIGH_PAYMENT_THRESHOLD = 300
LOW_PAYMENT_THRESHOLD = 50
MIN_HIGHCOST_DRUGS = 2
MIN_CLAIMS = 5  #
MIN_TOTAL_PAYMENT = 1000
MIN_MONTHS = 1
MIN_EARLY_PAYMENT = 50
COPAY_TOLERANCE = 0.05


def model2(person_df: pd.DataFrame, person_id: str | None = None) -> dict:
    """Calculate deductible for a single patient by analyzing payment patterns.

    Args:
        person_df: DataFrame containing rows for a single patient only
        person_id: Optional patient ID (will extract from df if not provided)

    Returns:
        dict with keys:
            - person_id: Patient identifier
            - estimated_deductible: Calculated deductible amount (None if not calculable)
            - estimated_deductible_reset_date: Date when deductible was met (None if not calculable)
            - model: Model name/version
            - additional_info: Dictionary with validation checks, errors, and model parameters
    """
    # Extract person_id if not provided
    if person_id is None:
        if "person_id" in person_df.columns and len(person_df) > 0:
            person_id = str(person_df["person_id"].iloc[0])
        else:
            person_id = "unknown"

    # Initialize response structure
    additional_info = {
        "model_params": {
            "year_filter": YEAR_FILTER,
            "high_cost_threshold": HIGH_COST_THRESHOLD,
            "high_payment_threshold": HIGH_PAYMENT_THRESHOLD,
            "low_payment_threshold": LOW_PAYMENT_THRESHOLD,
            "min_highcost_drugs": MIN_HIGHCOST_DRUGS,
        },
        "validation_checks": {},
        "errors": [],
        "warnings": [],
    }

    try:
        # Check for required columns
        required_cols = [
            "payment__patient_total",
            "payment__payment_total",
            "year_month",
        ]
        if not all(col in person_df.columns for col in required_cols):
            raise ValueError("Missing required columns")

        if len(person_df) == 0:
            raise ValueError("No commercial insurance claims found")

        # Filter to 2024 data
        if "year" in person_df.columns:
            person_2024 = person_df[person_df["year"] == YEAR_FILTER].copy()
        else:
            # Try to extract year from year_month
            person_df["year"] = person_df["year_month"].astype(str).str[:4].astype(int)
            person_2024 = person_df[person_df["year"] == YEAR_FILTER].copy()

        if len(person_2024) == 0:
            raise ValueError("No data for 2024")

        # Filter to high-cost drugs with valid payment data
        person_2024_highcost = person_2024[
            (person_2024["payment__payment_total"].notna())
            & (person_2024["payment__payment_total"] > HIGH_COST_THRESHOLD)
            & (person_2024["payment__patient_total"].notna())
        ].copy()

        additional_info["validation_checks"]["total_claims_2024"] = len(person_2024)
        additional_info["validation_checks"]["highcost_claims_2024"] = len(
            person_2024_highcost
        )

        if len(person_2024_highcost) < MIN_CLAIMS:
            raise ValueError(
                f"Insufficient high-cost drug claims in 2024 ({len(person_2024_highcost)} claims)"
            )

        # Check total patient payment threshold
        total_patient_payment = person_2024_highcost["payment__patient_total"].sum()
        additional_info["validation_checks"]["total_patient_payment_highcost"] = round(
            total_patient_payment, 2
        )

        if total_patient_payment < MIN_TOTAL_PAYMENT:
            raise ValueError(
                f"Low total payment on high-cost drugs: ${total_patient_payment:.2f}"
            )

        # Calculate deductible
        deductible_result = _calculate_deductible_amount(person_2024_highcost)

        if deductible_result is None:
            raise ValueError("Failed to detect deductible pattern")

        # Add calculation details to additional_info
        additional_info["calculation_details"] = {
            "total_patient_payment_2024": float(
                deductible_result["total_patient_payment_2024"]
            ),
            "num_highcost_drugs": deductible_result["num_highcost_drugs"],
            "deductible_met": deductible_result["deductible_met"],
        }

        return _create_response(
            person_id=person_id,
            deductible=float(deductible_result["deductible_amount"]),
            reset_date=deductible_result["reset_date"],
            additional_info=additional_info,
        )

    except Exception as e:
        additional_info["errors"].append(str(e))
        return _create_response(
            person_id=person_id,
            deductible=None,
            reset_date=None,
            additional_info=additional_info,
        )


def _calculate_deductible_amount(person_2024_highcost: pd.DataFrame) -> dict | None:
    """Internal function to calculate deductible from payment patterns.

    Returns dict with deductible_amount, reset_date, and other details, or None if not calculable.
    """
    # Sort by date
    person_2024_sorted = person_2024_highcost.sort_values("year_month").reset_index(
        drop=True
    )

    cumulative_payment = 0
    highcost_payments = []

    for _idx, row in person_2024_sorted.iterrows():
        patient_payment = row["payment__patient_total"]

        # Skip rows with missing payment data
        if pd.isna(patient_payment):
            continue

        # Add to cumulative total
        cumulative_payment += patient_payment

        # Track high-cost drug payments
        highcost_payments.append(
            {
                "date": row["year_month"],
                "payment": float(patient_payment),
                "total_payment": float(row["payment__payment_total"]),
                "cumulative": float(cumulative_payment),
            }
        )

    # Need at least MIN_HIGHCOST_DRUGS to detect pattern
    if len(highcost_payments) < MIN_HIGHCOST_DRUGS:
        return None

    # Analyze high-cost drug payments to find when deductible is met
    deductible_met = False
    deductible_amount = None
    reset_date = None

    for i in range(len(highcost_payments) - 1):
        current = highcost_payments[i]
        next_drug = highcost_payments[i + 1]

        # Check if patient suddenly pays much less on next high-cost drug
        # This suggests deductible has been met
        if (
            current["payment"] > HIGH_PAYMENT_THRESHOLD
            and next_drug["payment"] < LOW_PAYMENT_THRESHOLD
        ):
            deductible_met = True
            deductible_amount = current["cumulative"]
            reset_date = str(current["date"])
            break

    # If no clear pattern found, estimate deductible as cumulative payment up to middle point
    if not deductible_met and len(highcost_payments) >= MIN_HIGHCOST_DRUGS:
        # Find the point where payments drop significantly
        for i in range(len(highcost_payments) - 1):
            current = highcost_payments[i]
            next_drug = highcost_payments[i + 1]

            # Check for any significant drop in payment
            if current["payment"] > next_drug["payment"] * 2:
                deductible_met = True
                deductible_amount = current["cumulative"]
                reset_date = str(current["date"])
                break

    if not deductible_met:
        return None

    return {
        "deductible_amount": deductible_amount,
        "reset_date": reset_date,
        "deductible_met": deductible_met,
        "total_patient_payment_2024": cumulative_payment,
        "num_highcost_drugs": len(highcost_payments),
    }


def _create_response(
    person_id: str,
    deductible: float | None,
    reset_date: str | None,
    additional_info: dict,
) -> dict:
    """Create standardized response dictionary."""
    return {
        "person_id": person_id,
        "estimated_deductible": deductible,
        "estimated_deductible_reset_date": reset_date,
        "model": MODEL_NAME,
        "additional_info": additional_info,
    }
