"""Model 1.

Detect deductible reset by finding a streak of two zero-ratio non-generic claims.
Deductible = sum of ALL payment__patient_total up to the exact row where the streak starts.
"""

from typing import Any

import pandas as pd

ZERO_THRESHOLD = 0.01
NON_GENERIC_PAYMENT_THRESHOLD = 500
DECEMBER = 12
JANUARY = 1
JUNE = 6
JULY = 7


def model1(person_df: pd.DataFrame) -> dict[str, Any]:
    """Compute deductible estimate and reset metadata for a single patient."""
    person_id = person_df["person_id"].iloc[0] if len(person_df) > 0 else "unknown"

    try:
        required_cols = [
            "payment__patient_total",
            "payment__payment_total",
            "year_month",
            "person_id",
        ]
        if not all(col in person_df.columns for col in required_cols):
            raise ValueError("Missing required columns")

        # ----------------------------------------
        # 1. NON-GENERIC DF USED FOR STREAK DETECT
        # ----------------------------------------
        non_generic_df = person_df[
            (person_df["payment__payment_total"].notna())
            & (person_df["payment__payment_total"] > NON_GENERIC_PAYMENT_THRESHOLD)
            & (person_df["payment__patient_total"].notna())
        ].copy()

        if non_generic_df.empty:
            raise ValueError("No valid non-generic rows")

        # Sort by date so we detect streaks in order
        non_generic_df = non_generic_df.sort_values("year_month").reset_index(drop=True)

        # Compute payment ratio
        non_generic_df["payment_ratio"] = (
            non_generic_df["payment__patient_total"]
            / non_generic_df["payment__payment_total"]
        )

        non_generic_df["is_zero"] = non_generic_df["payment_ratio"] < ZERO_THRESHOLD

        # Identify zero-ratio streak
        non_generic_df["prev_zero"] = non_generic_df["is_zero"].shift(
            1, fill_value=False
        )
        non_generic_df["streak_start"] = (
            non_generic_df["is_zero"] & non_generic_df["prev_zero"]
        )

        if non_generic_df["streak_start"].sum() == 0:
            raise ValueError("No zero-ratio streak found")

        # ----------------------------------------
        # 2. GET TRUE CUTOFF: THE EXACT ROW
        # ----------------------------------------
        # The index in the non-generic DF
        first_streak_idx = non_generic_df.index[non_generic_df["streak_start"]][0]

        # Find the true timestamp of that row
        cutoff_ts = non_generic_df.loc[first_streak_idx, "year_month"]

        # But we also need the exact position relative to full person_df ordering.
        # Sort full df to align ordering correctly.
        full_df = person_df.sort_values("year_month").reset_index(drop=True)

        # Find the FIRST row in the full df that matches that timestamp AND is non-generic
        # This ensures we cut at the correct exact row within the month.
        non_gen_cutoff_row = person_df[
            (person_df["year_month"] == cutoff_ts)
            & (
                person_df["payment__payment_total"]
                == non_generic_df.loc[first_streak_idx, "payment__payment_total"]
            )
            & (
                person_df["payment__patient_total"]
                == non_generic_df.loc[first_streak_idx, "payment__patient_total"]
            )
        ]

        if non_gen_cutoff_row.empty:
            raise ValueError("Could not map non-generic streak row back to full df")

        # Get the FIRST match in time order inside full_df
        cutoff_full_idx = full_df.index[
            (full_df["year_month"] == cutoff_ts)
            & (
                full_df["payment__payment_total"]
                == non_generic_df.loc[first_streak_idx, "payment__payment_total"]
            )
            & (
                full_df["payment__patient_total"]
                == non_generic_df.loc[first_streak_idx, "payment__patient_total"]
            )
        ][0]

        # ----------------------------------------
        # 3. DEDUCTIBLE = sum of ALL claims BEFORE that exact row
        # ----------------------------------------
        deductible = float(
            full_df.loc[: cutoff_full_idx - 1, "payment__patient_total"].fillna(0).sum()
        )

        # ----------------------------------------
        # 4. Generalized reset date logic (any month)
        # Only run if deductible was successfully estimated
        # ----------------------------------------
        reset_date = None

        if deductible is not None:
            non_generic_df["year"] = (
                non_generic_df["year_month"].astype(str).str[:4].astype(int)
            )
            non_generic_df["month"] = (
                non_generic_df["year_month"].astype(str).str[-2:].astype(int)
            )

            # Create a sortable numeric month index (YYYYMM)
            non_generic_df["ym_int"] = (
                non_generic_df["year"] * 100 + non_generic_df["month"]
            )

            non_generic_df = non_generic_df.sort_values("ym_int").reset_index(drop=True)

            unique_months = sorted(non_generic_df["ym_int"].unique())

            for ym in unique_months:
                year = ym // 100
                month = ym % 100

                pre_rows = non_generic_df[non_generic_df["ym_int"] < ym]
                curr_rows = non_generic_df[non_generic_df["ym_int"] == ym]

                if not pre_rows.empty and not curr_rows.empty:
                    last_pre = pre_rows.iloc[-1]
                    first_curr = curr_rows.iloc[0]

                    if last_pre["is_zero"] and not first_curr["is_zero"]:
                        reset_date = f"{year}-{str(month).zfill(2)}-01"
                        break

        return {
            "person_id": person_id,
            "estimated_deductible": deductible,
            "estimated_deductible_reset_date": reset_date,
            "model": "Model 1",
            "additional_info": {
                "streak_index_non_generic_df": int(first_streak_idx),
                "cutoff_full_df_index": int(cutoff_full_idx),
                "cutoff_timestamp": str(cutoff_ts),
                "rows_in_full_df_before_cutoff": int(cutoff_full_idx),
            },
        }

    except Exception as e:
        return {
            "person_id": person_id,
            "estimated_deductible": None,
            "estimated_deductible_reset_date": None,
            "model": "Model 1",
            "additional_info": {"Error": str(e)},
        }
