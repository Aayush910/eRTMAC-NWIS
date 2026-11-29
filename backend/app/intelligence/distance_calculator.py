"""Great-circle distance and direction between points given as latitude/longitude (WGS84 degrees).

Assumes a spherical Earth (mean radius). Compared with the true ellipsoid the error is roughly 0.5 %
at most, which is fine for screening offset wells but not for surveying.
"""
import math
from typing import Optional

EARTH_RADIUS_KM = 6371.0088
COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_BOX_PADDING_DEG = 1e-6   # keeps points exactly on the radius from falling outside the box by rounding


def validate_coordinates(latitude: float, longitude: float) -> None:
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        raise ValueError("Coordinates must be finite numbers.")
    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90 degrees.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180 degrees.")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres:  a = sin²(Δφ/2) + cos φ1 · cos φ2 · sin²(Δλ/2);  d = 2R · asin(√a)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compass direction (0 = north, 90 = east) to head in, from point 1 towards point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)
    y = math.sin(d_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def compass_point(bearing_deg: float) -> str:
    return COMPASS[int((bearing_deg + 22.5) // 45) % 8]


def bounding_box(latitude: float, longitude: float, radius_km: float) -> tuple[float, float, Optional[list[tuple[float, float]]]]:
    """A latitude/longitude rectangle that contains the whole circle (used to pre-filter in the database).

    Returns (lat_min, lat_max, lon_ranges). lon_ranges is None when longitude cannot be restricted
    (the circle touches a pole), and has two ranges when the circle crosses the 180 degree line.
    """
    angular = radius_km / EARTH_RADIUS_KM  # radians
    lat_delta = math.degrees(angular) + _BOX_PADDING_DEG
    lat_min, lat_max = latitude - lat_delta, latitude + lat_delta
    if lat_min <= -90 or lat_max >= 90:
        return max(lat_min, -90.0), min(lat_max, 90.0), None

    ratio = math.sin(angular) / math.cos(math.radians(latitude))
    if ratio >= 1:
        return lat_min, lat_max, None
    lon_delta = math.degrees(math.asin(ratio)) + _BOX_PADDING_DEG
    lon_min, lon_max = longitude - lon_delta, longitude + lon_delta
    if lon_min < -180:
        ranges = [(lon_min + 360.0, 180.0), (-180.0, lon_max)]
    elif lon_max > 180:
        ranges = [(lon_min, 180.0), (-180.0, lon_max - 360.0)]
    else:
        ranges = [(lon_min, lon_max)]
    return lat_min, lat_max, ranges