"""Model 4.

Deductible estimation model based on deflection patterns.
This module detects high-to-low patient share drops to estimate deductibles.
"""

from typing import Any

import pandas as pd

MODEL_NAME = "model4"

# Constants
HIGH_SHARE = 0.95  # "almost full" patient share
LOW_SHARE = 0.80  # clearly lower share after deductible
VERY_LOW_SHARE = 0.60  # stronger drop, used when we don't have future claims
MIN_LARGE_CLAIM = 500.0  # only trust patterns on reasonably large claims
PERSISTENCE_MAX_SHARE = 0.90  # later claims should mostly stay below this
MIN_CLAIMS_REQUIRED = 2  # Minimum claims needed to run logic


def model4(person_df: pd.DataFrame) -> dict[str, Any]:
    """Deductible model based on a local deflection in patient share.

    Intuition:
      - Before deductible: patient pays a high fraction of the claim (approx HIGH_SHARE).
      - After deductible: patient share drops clearly (<= LOW_SHARE), and this pattern
        doesn't immediately bounce back.

    We look for:
      - A pair of consecutive large claims (i, i+1) where:
          claim i:   high patient_share (>= HIGH_SHARE)
          claim i+1: low  patient_share (<= LOW_SHARE)
      - And then a persistence check using later claims, if they exist.
    """
    if len(person_df) > 0 and "person_id" in person_df.columns:
        person_id = str(person_df["person_id"].iloc[0])
    else:
        person_id = "unknown"

    try:
        # --- Basic column checks ---
        required_cols = [
            "payment__patient_total",
            "payment__payment_total",
            "year_month",
        ]
        missing = [c for c in required_cols if c not in person_df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Rename df to claims_df to satisfy PD901 (generic variable name)
        claims_df = person_df.copy()

        # --- Clean and sort ---
        claims_df["payment__payment_total"] = pd.to_numeric(
            claims_df["payment__payment_total"], errors="coerce"
        ).fillna(0.0)
        claims_df["payment__patient_total"] = pd.to_numeric(
            claims_df["payment__patient_total"], errors="coerce"
        ).fillna(0.0)

        claims_df["year_month"] = pd.to_datetime(
            claims_df["year_month"], errors="coerce"
        )

        sort_cols = ["year_month"]
        if "rx_index" in claims_df.columns:
            sort_cols.append("rx_index")

        claims_df = claims_df.sort_values(sort_cols).reset_index(drop=True)

        if len(claims_df) < MIN_CLAIMS_REQUIRED:
            raise ValueError("Not enough claims to detect a deflection")

        if (claims_df["payment__payment_total"] <= 0).all():
            raise ValueError("All payment__payment_total are zero or missing")

        # --- Patient share + cumulative patient payment ---
        valid_total = claims_df["payment__payment_total"].where(
            claims_df["payment__payment_total"] > 0, pd.NA
        )
        claims_df["patient_share"] = claims_df["payment__patient_total"] / valid_total
        claims_df["cum_patient_paid"] = claims_df["payment__patient_total"].cumsum()

        # --- Main loop: look for a local high-to-low pattern ---
        trigger_idx = None
        n = len(claims_df)

        for i in range(n - 1):
            row_i = claims_df.iloc[i]
            row_j = claims_df.iloc[i + 1]

            # both claims should be "large" and have valid shares
            if (
                row_i["payment__payment_total"] < MIN_LARGE_CLAIM
                or row_j["payment__payment_total"] < MIN_LARGE_CLAIM
            ):
                continue

            if pd.isna(row_i["patient_share"]) or pd.isna(row_j["patient_share"]):
                continue

            # base pattern: high share -> low share
            if not (
                row_i["patient_share"] >= HIGH_SHARE
                and row_j["patient_share"] <= LOW_SHARE
            ):
                continue

            # candidate found; now check persistence using up to 2 future claims
            follow = claims_df.iloc[i + 2 : i + 4]

            if not follow.empty:
                low_follow = follow["patient_share"] <= PERSISTENCE_MAX_SHARE
                if low_follow.any():
                    trigger_idx = i + 1  # treat low-share row as trigger
                    break
                else:
                    # bounce-back to high share -> treat as noise, continue search
                    continue
            else:
                # no future data; require a strong drop on its own
                if row_j["patient_share"] <= VERY_LOW_SHARE:
                    trigger_idx = i + 1
                    break
                else:
                    continue

        if trigger_idx is None:
            # No suitable deflection found for this person
            return {
                "person_id": person_id,
                "estimated_deductible": None,
                "estimated_deductible_reset_date": None,
                "model": MODEL_NAME,
                "additional_info": {
                    "note": "no clear high-to-low patient share deflection detected"
                },
            }

        # --- Deductible estimate at the trigger claim ---
        trigger_row = claims_df.iloc[trigger_idx]
        deductible_estimate = float(trigger_row["cum_patient_paid"])

        reset_ts = trigger_row["year_month"]
        reset_date_str = None
        if pd.notna(reset_ts):
            reset_date_str = reset_ts.date().isoformat()

        return {
            "person_id": person_id,
            "estimated_deductible": deductible_estimate,
            "estimated_deductible_reset_date": reset_date_str,
            "model": MODEL_NAME,
            "additional_info": {
                "trigger_row_index": int(trigger_idx),
                "patient_share_at_trigger": float(trigger_row["patient_share"]),
                "payment_total_at_trigger": float(
                    trigger_row["payment__payment_total"]
                ),
                "patient_total_at_trigger": float(
                    trigger_row["payment__patient_total"]
                ),
                "thresholds": {
                    "HIGH_SHARE": HIGH_SHARE,
                    "LOW_SHARE": LOW_SHARE,
                    "VERY_LOW_SHARE": VERY_LOW_SHARE,
                    "MIN_LARGE_CLAIM": MIN_LARGE_CLAIM,
                    "PERSISTENCE_MAX_SHARE": PERSISTENCE_MAX_SHARE,
                },
            },
        }

    except Exception as e:
        return {
            "person_id": person_id,
            "estimated_deductible": None,
            "estimated_deductible_reset_date": None,
            "model": MODEL_NAME,
            "additional_info": {"Error": str(e)},
        }
