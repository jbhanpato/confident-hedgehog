from __future__ import annotations


def to_float(val: object) -> float:
    """Robust float conversion used across feature utilities."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")

