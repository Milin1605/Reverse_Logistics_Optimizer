"""Presentation-only numerical formatting and comparison helpers."""

from math import isfinite
from typing import Any


def format_decimal(value: Any, *, fixed: bool = False) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(numeric):
        return "N/A"
    if fixed:
        return f"{numeric:,.2f}"
    text = f"{numeric:,.2f}".rstrip("0").rstrip(".")
    return text


def format_count(value: Any, unit: str = "items") -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(numeric):
        return "N/A"
    rounded = int(round(numeric))
    return f"{rounded:,} {unit}"


def format_distance(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(numeric):
        return "N/A"
    return f"{format_decimal(numeric)} km"


def format_time(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(numeric):
        return "N/A"
    return f"{format_decimal(numeric)} min"


def format_percent(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(numeric):
        return "N/A"
    return f"{format_decimal(numeric)}%"


def format_ratio(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(numeric):
        return "N/A"
    return format_decimal(numeric)


def safe_relative_change(baseline: Any, optimized: Any) -> str:
    """Return relative change, or N/A for missing or zero baselines."""
    try:
        before = float(baseline)
        after = float(optimized)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(before) or not isfinite(after) or before == 0:
        return "N/A"
    change = (after - before) / abs(before) * 100
    sign = "+" if change > 0 else ""
    return f"{sign}{format_decimal(change)}%"


def absolute_change(baseline: Any, optimized: Any) -> str:
    try:
        before = float(baseline)
        after = float(optimized)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(before) or not isfinite(after):
        return "N/A"
    change = after - before
    sign = "+" if change > 0 else ""
    return f"{sign}{format_decimal(change)}"


def percentage_point_change(baseline: Any, optimized: Any) -> str:
    try:
        before = float(baseline)
        after = float(optimized)
    except (TypeError, ValueError):
        return "N/A"
    if not isfinite(before) or not isfinite(after):
        return "N/A"
    change = after - before
    sign = "+" if change > 0 else ""
    return f"{sign}{format_decimal(change)} percentage points"


KPI_PRIMARY_PAGES = {
    "Active stores": ("Overview", "stores"),
    "Available crates": ("Overview", "stores"),
    "Available bottles": ("Overview", "stores"),
    "Pickup requests": ("Overview", "stores"),
    "Generated routes": ("Optimization", "routes"),
    "Time slots used": ("Route Planning", "schedule"),
    "Vehicle utilization": ("Insights & Reports", "evaluation"),
    "Store coverage": ("Insights & Reports", "evaluation"),
    "Total distance travelled": ("Insights & Reports", "evaluation"),
    "Total operational time": ("Insights & Reports", "evaluation"),
}
