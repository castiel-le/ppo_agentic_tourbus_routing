"""Road-class speed groups, time slots, and 45-seat bus road-width constants."""

from __future__ import annotations

SLOTS: tuple[str, ...] = ("morning", "ban_noon", "afternoon", "ban_evening", "night")
BAN_SLOTS: frozenset[str] = frozenset({"ban_noon", "ban_evening"})

GROUP_OF: dict[str, str] = {
    "motorway": "fast",
    "motorway_link": "fast",
    "trunk": "fast",
    "trunk_link": "fast",
    "primary": "primary",
    "primary_link": "primary",
    "secondary": "secondary",
    "secondary_link": "secondary",
    "tertiary": "tertiary",
    "tertiary_link": "tertiary",
    "unclassified": "minor",
    "road": "minor",
    "residential": "local",
    "living_street": "local",
}
GROUPS: tuple[str, ...] = ("fast", "primary", "secondary", "tertiary", "minor", "local")

# 45-seat tour bus road-width thresholds (metres).
NARROW_WIDTH_M: float = 5.5
DEFAULT_WIDTH_M: float = 7.5
MAX_WIDTH_NORM_M: float = 15.0
