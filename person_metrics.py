"""Person-level metrics extraction and computation.

This module provides utilities for extracting and computing metrics
from individual person records without processing entire files.
Reuses flattening logic from data_flattening_lib for consistency.
"""

from typing import Any


def flatten_dict(
    data: dict[str, Any], parent_key: str = "", sep: str = "__"
) -> dict[str, Any]:
    """Recursively flatten a nested dictionary.

    Args:
        data: Dictionary to flatten
        parent_key: Key prefix for nested fields
        sep: Separator for nested keys (default: "__")

    Returns:
        Flattened dictionary with dunder notation for nested keys

    Example:
        >>> flatten_dict({"payment": {"total": 100}})
        {"payment__total": 100}
    """
    items: list[tuple[str, Any]] = []
    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            items.extend(flatten_dict(value, new_key, sep=sep).items())
        else:
            items.append((new_key, value))
    return dict(items)


def extract_rx_claims_flattened(person_record: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract and flatten all rx_claims from a person record.

    Args:
        person_record: Full person record (JSON parsed dict)

    Returns:
        List of flattened rx claim dictionaries with person_id attached

    Example:
        >>> record = {"person_id": "123", "rx_claims": [{...}, {...}]}
        >>> claims = extract_rx_claims_flattened(record)
        >>> len(claims)
        2
    """
    person_id = person_record.get("person_id")
    rx_claims = person_record.get("rx_claims", [])

    flattened_claims = []
    for rx_index, rx_claim in enumerate(rx_claims):
        flattened_rx = flatten_dict(rx_claim)
        flattened_rx["person_id"] = person_id
        flattened_rx["rx_index"] = rx_index
        flattened_claims.append(flattened_rx)

    return flattened_claims


def compute_person_total(
    person_record: dict[str, Any],
    field_path: str,
    operation: str = "sum",
) -> float:
    """Compute an aggregate value across a person's claims.

    Args:
        person_record: Full person record (JSON parsed dict)
        field_path: Flattened field path (e.g., "payment__primary_payer_paid")
        operation: Aggregation operation - "sum", "count", "max", "min", "avg"

    Returns:
        Computed aggregate value

    Raises:
        ValueError: If operation is not supported

    Example:
        >>> record = {"person_id": "123", "rx_claims": [...]}
        >>> total = compute_person_total(record, "payment__patient_total", "sum")
        >>> total
        150.25
    """
    flattened_claims = extract_rx_claims_flattened(person_record)

    if not flattened_claims:
        return 0.0

    # Extract values for the specified field
    values = []
    for claim in flattened_claims:
        value = claim.get(field_path)
        if value is not None:
            try:
                values.append(float(value))
            except (ValueError, TypeError):
                # Skip non-numeric values
                continue

    if not values:
        return 0.0

    # Perform the requested operation
    if operation == "sum":
        return sum(values)
    elif operation == "count":
        return float(len(values))
    elif operation == "max":
        return max(values)
    elif operation == "min":
        return min(values)
    elif operation == "avg":
        return sum(values) / len(values)
    else:
        raise ValueError(
            f"Unsupported operation: {operation}. "
            f"Supported: sum, count, max, min, avg"
        )


def compute_claim_count(person_record: dict[str, Any]) -> int:
    """Count the number of rx claims for a person.

    Args:
        person_record: Full person record (JSON parsed dict)

    Returns:
        Number of rx claims

    Example:
        >>> record = {"person_id": "123", "rx_claims": [{...}, {...}]}
        >>> compute_claim_count(record)
        2
    """
    return len(person_record.get("rx_claims", []))


def get_person_demographic(
    person_record: dict[str, Any], field: str, default: str | int | float | None = None
) -> str | int | float | None:
    """Extract a demographic field from a person record.

    Args:
        person_record: Full person record (JSON parsed dict)
        field: Field name in patient object (e.g., "age", "state", "gender")
        default: Default value if field is missing

    Returns:
        Field value or default

    Example:
        >>> record = {"person_id": "123", "patient": {"age": 45, "state": "CA"}}
        >>> get_person_demographic(record, "age")
        45
        >>> get_person_demographic(record, "city", "Unknown")
        'Unknown'
    """
    patient_data = person_record.get("patient", {})
    return patient_data.get(field, default)
