"""Deductible estimation model 3 based on inflection point detection.

This model estimates deductible by:
1. Calculating patient payment percentage: patient_total / payment_total
2. Filtering out low-cost drugs (<$500) to exclude generic drugs
3. Finding inflection points: when percentage goes from 100% → <100%
4. Estimating deductible as average of (last 100% paid amount + first <100% paid amount)
5. Tracking deductible resets when payment goes back to 100%
"""

from typing import Any

import pandas as pd

# Constants for deductible estimation
MIN_HIGH_COST_THRESHOLD = 500  # Minimum cost to exclude generic drugs
MIN_DATA_POINTS = 2  # Minimum number of high-cost data points needed
FULL_PAYMENT_THRESHOLD = (
    99.5  # Threshold % to consider as full payment (allows for rounding)
)


def _estimate_deductibles_for_year(patient_year_data: pd.DataFrame) -> list[dict]:
    """Estimate deductible for a single patient in a single year.

    Args:
        patient_year_data: DataFrame containing prescription data for a single patient-year

    Returns:
        List of dictionaries, each containing deductible cycle information
    """
    results = []

    # Filter for inflection point detection:
    # 1. High-cost drugs (>= $500) to exclude generics
    # 2. Must have primary_payer__plan_id (indicates insurance coverage)
    high_cost_mask = (
        patient_year_data["payment__payment_total"] >= MIN_HIGH_COST_THRESHOLD
    ) & (patient_year_data["primary_payer__plan_id"].notna())

    # Track cumulative costs (including all drugs)
    patient_year_data = patient_year_data.copy()
    patient_year_data["cumulative_patient_paid"] = patient_year_data[
        "payment__patient_total"
    ].cumsum()

    # Find inflection points using high-cost drugs with insurance coverage only
    high_cost_data = patient_year_data[high_cost_mask].copy()

    if len(high_cost_data) < MIN_DATA_POINTS:
        # Not enough data to determine inflection point
        return results

    # Identify state changes: 100% -> <100% (inflection) and <100% -> 100% (reset)
    high_cost_data["is_full_payment"] = (
        high_cost_data["patient_pct"] >= FULL_PAYMENT_THRESHOLD
    )

    i = 0
    while i < len(high_cost_data) - 1:
        # Look for inflection point: True -> False (100% -> <100%)
        if (
            high_cost_data.iloc[i]["is_full_payment"]
            and not high_cost_data.iloc[i + 1]["is_full_payment"]
        ):
            # Found inflection point
            last_full_payment_row = high_cost_data.iloc[i]
            first_partial_payment_row = high_cost_data.iloc[i + 1]

            # Get cumulative amounts at inflection
            last_full_cumulative = last_full_payment_row["cumulative_patient_paid"]
            first_partial_cumulative = first_partial_payment_row[
                "cumulative_patient_paid"
            ]

            # Estimated deductible is average of these two amounts
            estimated_deductible = (last_full_cumulative + first_partial_cumulative) / 2

            inflection_date = first_partial_payment_row["year_month"]

            # Look for reset point: False -> True (<100% -> 100%)
            reset_date = None
            for j in range(i + 2, len(high_cost_data)):
                if high_cost_data.iloc[j]["is_full_payment"]:
                    reset_date = high_cost_data.iloc[j]["year_month"]
                    i = j  # Continue searching from reset point
                    break

            results.append(
                {
                    "estimated_deductible": float(estimated_deductible),
                    "inflection_date": inflection_date,
                    "deductible_reset_date": reset_date,
                    "last_full_payment_amount": float(
                        last_full_payment_row["payment__patient_total"]
                    ),
                    "first_partial_payment_amount": float(
                        first_partial_payment_row["payment__patient_total"]
                    ),
                    "last_full_payment_cumulative": float(last_full_cumulative),
                    "first_partial_payment_cumulative": float(first_partial_cumulative),
                }
            )

            if reset_date is None:
                break  # No reset found, done with this year

        i += 1

    return results


def model3(person_df: pd.DataFrame) -> dict[str, Any]:
    """Estimate deductible using inflection point detection method.

    Args:
        person_df: DataFrame with patient and rx data for a single person.
                  Expected columns: person_id, year_month, payment__patient_total,
                  payment__payment_total

    Returns:
        Dictionary with keys:
        - person_id: string
        - estimated_deductible: float (or None if cannot estimate)
        - estimated_deductible_reset_date: string YYYY-MM-DD (or None)
        - model: string 'model3'
        - additional_info: dict with all deductible cycles and estimation details
    """
    person_id = person_df["person_id"].iloc[0] if len(person_df) > 0 else "unknown"

    try:
        # Filter for rows with complete payment data
        required_cols = [
            "payment__patient_total",
            "payment__payment_total",
            "primary_payer__plan_id",
        ]
        if not all(col in person_df.columns for col in required_cols):
            raise ValueError(f"Missing required columns: {required_cols}")

        # Filter out rows with null or zero payment_total
        valid_data = person_df[
            person_df["payment__patient_total"].notna()
            & person_df["payment__payment_total"].notna()
            & (person_df["payment__payment_total"] > 0)
        ].copy()

        if len(valid_data) == 0:
            raise ValueError("No valid payment data available")

        # Track claims with vs without insurance coverage
        claims_with_plan_id = valid_data["primary_payer__plan_id"].notna().sum()
        claims_without_plan_id = valid_data["primary_payer__plan_id"].isna().sum()

        # Calculate patient payment percentage
        valid_data["patient_pct"] = (
            valid_data["payment__patient_total"]
            / valid_data["payment__payment_total"]
            * 100
        )

        # Extract year from year_month for grouping
        if "year_month" not in valid_data.columns:
            raise ValueError("year_month column required for temporal analysis")

        valid_data["year"] = valid_data["year_month"].str[:4].astype(int)

        # Sort by person_id, year, year_month, and rx_index if available
        sort_cols = ["year", "year_month"]
        if "rx_index" in valid_data.columns:
            sort_cols.append("rx_index")
        valid_data = valid_data.sort_values(sort_cols).reset_index(drop=True)

        # Run algorithm for each year
        all_deductible_cycles = []
        for year, year_data in valid_data.groupby("year"):
            year_results = _estimate_deductibles_for_year(year_data)
            for result in year_results:
                result["year"] = int(year)
                all_deductible_cycles.append(result)

        if len(all_deductible_cycles) == 0:
            raise ValueError(
                "No deductible inflection points detected. "
                "Patient may not have met deductible or has insufficient high-cost claims."
            )

        # Use the first (earliest) deductible as the primary estimate
        primary_cycle = all_deductible_cycles[0]

        # Format reset date as YYYY-MM-DD (approximating to first of month)
        reset_date_formatted = None
        if primary_cycle.get("deductible_reset_date"):
            reset_date_formatted = f"{primary_cycle['deductible_reset_date']}-01"

        return {
            "person_id": person_id,
            "estimated_deductible": primary_cycle["estimated_deductible"],
            "estimated_deductible_reset_date": reset_date_formatted,
            "model": "model3",
            "additional_info": {
                "num_deductible_cycles": len(all_deductible_cycles),
                "all_cycles": all_deductible_cycles,
                "primary_cycle_year": primary_cycle["year"],
                "primary_cycle_inflection_date": primary_cycle["inflection_date"],
                "total_claims_analyzed": int(len(valid_data)),
                "claims_with_insurance_coverage": int(claims_with_plan_id),
                "claims_without_insurance_coverage": int(claims_without_plan_id),
                "high_cost_claims": int(
                    (
                        valid_data["payment__payment_total"] >= MIN_HIGH_COST_THRESHOLD
                    ).sum()
                ),
                "high_cost_claims_with_coverage": int(
                    (
                        (
                            valid_data["payment__payment_total"]
                            >= MIN_HIGH_COST_THRESHOLD
                        )
                        & (valid_data["primary_payer__plan_id"].notna())
                    ).sum()
                ),
            },
        }

    except Exception as e:
        return {
            "person_id": person_id,
            "estimated_deductible": None,
            "estimated_deductible_reset_date": None,
            "model": "model3",
            "additional_info": {"Error": str(e)},
        }
