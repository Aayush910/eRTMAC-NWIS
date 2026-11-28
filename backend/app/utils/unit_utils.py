"""Unit conversion helpers."""

FEET_TO_METRES = 0.3048
_METRE_UNITS = {"m", "metre", "metres", "meter", "meters"}
_FOOT_UNITS = {"ft", "foot", "feet"}


def to_metres(value: float, unit: str) -> float:
    unit = unit.lower()
    if unit in _METRE_UNITS:
        return value
    if unit in _FOOT_UNITS:
        return round(value * FEET_TO_METRES, 2)
    raise ValueError(f"Unsupported depth unit: {unit}")