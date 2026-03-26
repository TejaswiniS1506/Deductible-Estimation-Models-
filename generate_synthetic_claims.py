"""
generate_synthetic_claims.py
----------------------------
Generates synthetic patient claims data that mirrors the schema used in
the Apollo Care deductible estimation project.

WHY THIS EXISTS:
    The real dataset (~25 GB) contains proprietary pharmaceutical claims
    and cannot be shared publicly. This script produces structurally
    identical data using randomly sampled values so that the full
    pipeline (flattening → sampling → models → notebooks) can be run
    end-to-end without any real patient records.

WHAT IT PRODUCES:
    A single NDJSON file where each line is one patient-month record.
    The cost fields inside each record are JSON-encoded, matching the
    exact shape that the flattening utilities expect.

USAGE:
    uv run python synthetic_data/generate_synthetic_claims.py \
        --n_patients 5000 \
        --output data/synthetic_claims.ndjson

    Or just run it with defaults:
    uv run python synthetic_data/generate_synthetic_claims.py
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration — these mirror the real data's statistical properties
# but are not derived from any real patient record
# ---------------------------------------------------------------------------

GENERIC_DRUG_NAMES = [
    "metformin", "lisinopril", "atorvastatin", "amlodipine",
    "omeprazole", "levothyroxine", "simvastatin", "metoprolol",
]

BRAND_DRUG_NAMES = [
    "Humira", "Keytruda", "Skyrizi", "Dupixent",
    "Ozempic", "Eliquis", "Jardiance", "Xarelto",
]

INSURANCE_TYPES = ["commercial", "medicare_advantage", "medicaid", "self_pay"]

# Typical annual deductible amounts seen in commercial plans
DEDUCTIBLE_AMOUNTS = [500, 1000, 1500, 2000, 2500, 3000, 4000, 6000]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def random_date_in_year(year: int) -> date:
    """Returns a random date within the given calendar year."""
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def generate_cost_sharing(
    has_deductible: bool,
    deductible_met: bool,
    drug_cost: float,
) -> dict:
    """
    Simulate how cost is split between patient and insurance.

    The key insight the real models exploit: before the deductible is met,
    the patient pays a high share (often 80-100%). After it's met, they
    typically pay only their copay/coinsurance (5-30%).

    Args:
        has_deductible: Whether the patient's plan includes a deductible.
        deductible_met: Whether the deductible has already been reached
                        at the time of this claim.
        drug_cost: Total cost of the drug for this claim.

    Returns:
        dict with patient_pay, insurance_pay, and patient_pay_pct.
    """
    if not has_deductible:
        # Flat copay-style plan — patient share is consistently low
        patient_pct = random.uniform(0.05, 0.20)
    elif not deductible_met:
        # Pre-deductible: patient absorbs most of the cost
        patient_pct = random.uniform(0.70, 1.00)
    else:
        # Post-deductible: insurance kicks in, patient pays small share
        patient_pct = random.uniform(0.05, 0.25)

    patient_pay = round(drug_cost * patient_pct, 2)
    insurance_pay = round(drug_cost - patient_pay, 2)

    return {
        "patient_pay": patient_pay,
        "insurance_pay": insurance_pay,
        "patient_pay_pct": round(patient_pct, 4),
    }


def simulate_patient(patient_id: int, start_year: int = 2023) -> list[dict]:
    """
    Generate 12–24 months of synthetic claim records for a single patient.

    Each record represents one month of claims. The monthly record includes
    JSON-encoded rx_claims (one or more prescriptions that month), matching
    the nested structure of the real NDJSON source data.

    Args:
        patient_id: Unique integer identifier for this patient.
        start_year: The calendar year the patient's history begins.

    Returns:
        List of dicts, one per patient-month, ready to be written as NDJSON.
    """
    # Randomly assign plan characteristics for this patient
    insurance_type = random.choice(INSURANCE_TYPES)
    has_deductible = insurance_type != "medicaid" and random.random() > 0.2
    deductible_amount = random.choice(DEDUCTIBLE_AMOUNTS) if has_deductible else 0

    # Deductible resets on January 1 for most plans (some reset mid-year)
    reset_month = 1 if random.random() > 0.15 else random.randint(4, 9)

    # Pick 1–3 drugs this patient takes regularly
    n_brand = random.choices([0, 1, 2], weights=[0.5, 0.35, 0.15])[0]
    patient_drugs = (
        random.sample(BRAND_DRUG_NAMES, n_brand)
        + random.sample(GENERIC_DRUG_NAMES, min(3, 3 - n_brand))
    )

    records = []
    n_months = random.randint(12, 24)
    cumulative_spend = 0.0  # tracks spend toward deductible within the year

    for month_offset in range(n_months):
        # Figure out the current calendar month
        total_month = (start_year - 2023) * 12 + month_offset
        year = 2023 + total_month // 12
        month = total_month % 12 + 1

        # Reset cumulative spend when the plan year turns over
        if month == reset_month:
            cumulative_spend = 0.0

        deductible_met = (not has_deductible) or (cumulative_spend >= deductible_amount)

        # Generate 1–3 individual prescription claims this month
        rx_claims = []
        for drug in random.sample(patient_drugs, k=random.randint(1, len(patient_drugs))):
            is_brand = drug in BRAND_DRUG_NAMES
            # Brand drugs cost more; simulate a realistic range
            drug_cost = (
                round(random.uniform(200, 2000), 2)
                if is_brand
                else round(random.uniform(15, 120), 2)
            )

            cost_split = generate_cost_sharing(has_deductible, deductible_met, drug_cost)
            cumulative_spend += cost_split["patient_pay"]

            rx_claims.append({
                "drug_name": drug,
                "drug_type": "brand" if is_brand else "generic",
                "fill_date": str(random_date_in_year(year)),
                "drug_cost": drug_cost,
                **cost_split,
            })

        record = {
            "patient_id": f"SYN_{patient_id:07d}",  # SYN_ prefix flags synthetic data
            "year": year,
            "month": month,
            "insurance_type": insurance_type,
            # Ground-truth labels — only available in synthetic data, not real data
            "_synthetic_has_deductible": has_deductible,
            "_synthetic_deductible_amount": deductible_amount,
            "_synthetic_reset_month": reset_month,
            "_synthetic_deductible_met_this_month": deductible_met,
            # Nested claims JSON, mirroring the real data format
            "rx_claims": json.dumps(rx_claims),
        }
        records.append(record)

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(n_patients: int, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    with open(output_path, "w") as f:
        for patient_id in range(n_patients):
            patient_records = simulate_patient(patient_id)
            for record in patient_records:
                f.write(json.dumps(record) + "\n")
                total_records += 1

            # Simple progress indicator every 500 patients
            if (patient_id + 1) % 500 == 0:
                print(f"  Generated {patient_id + 1}/{n_patients} patients...")

    print(f"\nDone. {total_records:,} records written to {output_path}")
    print(
        "\nNote: Records prefixed with SYN_ are purely synthetic. "
        "Fields beginning with _synthetic_ are ground-truth labels "
        "that do not exist in the real dataset."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic Apollo Care claims data.")
    parser.add_argument(
        "--n_patients", type=int, default=5000,
        help="Number of synthetic patients to generate (default: 5000)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/synthetic_claims.ndjson"),
        help="Output file path (default: data/synthetic_claims.ndjson)",
    )
    args = parser.parse_args()
    main(args.n_patients, args.output)
