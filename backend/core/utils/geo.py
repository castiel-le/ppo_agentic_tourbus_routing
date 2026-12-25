"""Hàm hình học dùng chung."""

import re
import unicodedata

import numpy as np


def haversine_m(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance using a spherical Earth.

    Args:
        lat1: First latitude in degrees, scalar, NumPy array, or pandas Series.
        lon1: First longitude in degrees, scalar, NumPy array, or pandas Series.
        lat2: Second latitude in degrees, scalar, NumPy array, or pandas Series.
        lon2: Second longitude in degrees, scalar, NumPy array, or pandas Series.

    Returns:
        Distance in metres, with shape determined by NumPy broadcasting.
    """
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def point_in_polygon(lat: float, lon: float, polygon) -> bool:
    """Test a point against a polygon with the ray-casting algorithm.

    Args:
        lat: Point latitude in degrees.
        lon: Point longitude in degrees.
        polygon: Sequence of (latitude, longitude) vertices.

    Returns:
        Whether the ray-casting test places the point inside. An empty polygon
        returns False; boundary points are not handled consistently.
    """
    inside, n = False, len(polygon)
    for i in range(n):
        y1, x1 = polygon[i]
        y2, x2 = polygon[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            x_cross = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_cross:
                inside = not inside
    return inside


def normalize_road_name(name) -> str:
    """Normalize a road name for matching.

    Args:
        name: A value to convert to text; false values produce an empty string.

    Returns:
        Lowercase NFC text with collapsed whitespace and a leading "đường" or
        "duong" removed, except for the configured road-type prefixes.
    """
    if not name:
        return ""
    name = unicodedata.normalize("NFC", str(name)).strip().lower()
    # Bỏ tiền tố "đường" trừ khi nó là một phần của tên (đường tỉnh 609, đường cao tốc…)
    name = re.sub(
        r"^(đường|duong)\s+(?!(tỉnh|huyện|xã|cao tốc|sắt|tinh|huyen)\b)", "", name
    )
    return re.sub(r"\s+", " ", name)


def _encode_signed(value: int) -> str:
    v = ~(value << 1) if value < 0 else (value << 1)
    chars: list[str] = []
    while v >= 0x20:
        chars.append(chr((0x20 | (v & 0x1F)) + 63))
        v >>= 5
    chars.append(chr(v + 63))
    return "".join(chars)


def encode_polyline(coords, precision: int = 6) -> str:
    """Encode a sequence of ``(lon, lat)`` points as a compact Google polyline string."""
    if not coords:
        return ""
    factor = 10**precision
    out: list[str] = []
    prev_lon = 0
    prev_lat = 0
    for pt in coords:
        lon = round(float(pt[0]) * factor)
        lat = round(float(pt[1]) * factor)
        out.append(_encode_signed(lon - prev_lon))
        out.append(_encode_signed(lat - prev_lat))
        prev_lon, prev_lat = lon, lat
    return "".join(out)


def decode_polyline(encoded: str, precision: int = 6) -> list[list[float]]:
    """Decode a compact polyline string into ``[[lon, lat], ...]`` coordinates."""
    if not encoded:
        return []
    inv = 1.0 / (10**precision)
    coords: list[list[float]] = []
    idx = 0
    n = len(encoded)
    lon = 0
    lat = 0
    while idx < n:
        for axis in (0, 1):
            shift = 0
            result = 0
            while True:
                b = ord(encoded[idx]) - 63
                idx += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if (result & 1) else (result >> 1)
            if axis == 0:
                lon += delta
            else:
                lat += delta
        coords.append([lon * inv, lat * inv])
    return coords
