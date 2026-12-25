"""Typed JSON contracts shared by the web API and solver-process bridge."""

from __future__ import annotations

from typing import Literal, TypeAlias

from typing_extensions import NotRequired, TypeAliasType, TypedDict

AlgorithmName: TypeAlias = Literal["ppo", "dijkstra"]
RunStatus: TypeAlias = Literal["running", "result", "error", "stopped"]
GraphStatus: TypeAlias = Literal["loading", "ready", "error"]
Coordinate: TypeAlias = tuple[float, float]
JSONValue = TypeAliasType(
    "JSONValue",
    "str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]",
)
JSONObject: TypeAlias = dict[str, JSONValue]


class RouteReference(TypedDict):
    """Ordered point IDs for a completed route."""

    route: list[str]


class LineGeometry(TypedDict):
    """GeoJSON LineString geometry for the road route."""

    type: Literal["LineString"]
    coordinates: list[Coordinate]


class RoadInstruction(TypedDict):
    """Estimated manoeuvre and distance along a road."""

    action: str
    road: str
    distance_m: float
    coordinate: Coordinate
    coordinates: list[Coordinate]


class RouteSnapshot(RouteReference):
    """Serialized road route and its measured values."""

    score: float
    distance_km: float
    duration_min: float
    collected: list[str]
    geometry: LineGeometry
    narrow_m: float
    unknown_width_m: float
    banned_m: NotRequired[float]
    u_turns: NotRequired[int]
    instructions: list[RoadInstruction]


class SearchParameters(TypedDict):
    """Validated parameters passed to an isolated solver process."""

    algorithm: AlgorithmName
    start: str
    end: str
    budget_min: float
    departure: str
    seed: int
    checkpoint: NotRequired[str | None]


class RunStatusPayload(TypedDict):
    """Current computation state and its final route."""

    status: RunStatus
    result: RouteSnapshot | None
    message: str | None


class PointMetadata(TypedDict):
    """Location metadata used for markers and endpoint selectors."""

    id: str
    name: str
    lat: float
    lon: float
    kind: str
    score: float
    routing_available: NotRequired[bool]
    snap_distance_m: NotRequired[float]


class GraphStatusPayload(TypedDict):
    """Road-dataset readiness and startup timing diagnostics."""

    graph: GraphStatus
    message: str | None
    graph_loads: int
    graph_seconds: float | None


class BootstrapPayload(TypedDict):
    """Initial location, boundary, default-input, and readiness payload."""

    points: list[PointMetadata]
    matrix: str
    ring: JSONObject
    defaults: SearchParameters
    status: GraphStatusPayload


class RunCreatedPayload(TypedDict):
    """Identifier used to check, stop, or download the new run."""

    id: str


class RunStoppedPayload(TypedDict):
    """Terminal or already-completed status after a stop request."""

    status: RunStatus
