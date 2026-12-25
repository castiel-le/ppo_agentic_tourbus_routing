/**
 * Browser-side documentation of the JSON contracts in backend/api/schemas.py.
 *
 * @typedef {"ppo" | "dijkstra"} AlgorithmName
 *
 * @typedef {Object} SearchParameters
 * @property {AlgorithmName} algorithm - Selected solver (PPO or Dijkstra baseline).
 * @property {string} start - Start point ID.
 * @property {string} end - Distinct destination ID.
 * @property {number} budget_min - Positive estimated travel-time budget in minutes.
 * @property {string} departure - Local departure time HH:MM.
 * @property {number} seed - Random seed for PPO sampling.
 *
 * @typedef {Object} RouteSnapshot
 * @property {string[]} route - Ordered final-route IDs from start through destination.
 * @property {number} score - Unique selected/passed POI score.
 * @property {number} distance_km - Sum of road-edge lengths.
 * @property {number} duration_min - Estimated travel time in minutes.
 * @property {number} narrow_m - Length of matched narrow roads (< 5.5 m).
 * @property {number} unknown_width_m - Length without a matched road width.
 * @property {number} [banned_m] - Length on central-ring banned roads during rush hours.
 * @property {number} [u_turns] - Number of U-turns along the route.
 * @property {{type: "LineString", coordinates: number[][]}} geometry - Road geometry.
 * @property {{action: string, road: string, distance_m: number, coordinate: number[], coordinates: number[][]}[]} instructions - Estimated road changes.
 * @property {string[]} collected - Unique credited POI IDs.
 *
 * @typedef {Object} PointMetadata
 * @property {string} id - Stable point ID.
 * @property {string} name - Configured display name.
 * @property {number} lat - Latitude in degrees.
 * @property {number} lon - Longitude in degrees.
 * @property {string} kind - Hub or POI.
 * @property {number} score - Configured score, zero for hubs.
 * @property {boolean} [routing_available] - Within the road-node snapping limit.
 * @property {number} [snap_distance_m] - Distance to the nearest road node.
 *
 * @typedef {Object} RunStatusPayload
 * @property {"running" | "result" | "error" | "stopped"} status - Computation state.
 * @property {RouteSnapshot | null} result - Completed road route after success.
 * @property {string | null} message - Failure explanation.
 *
 * @typedef {Object} GraphStatusPayload
 * @property {"loading" | "ready" | "error"} graph - Dataset readiness state.
 * @property {string | null} message - Initialization failure explanation.
 * @property {number} graph_loads - Dataset load count for this session.
 * @property {number | null} graph_seconds - Startup load duration.
 *
 * @typedef {Object} BootstrapPayload
 * @property {PointMetadata[]} points - Available road-graph locations.
 * @property {string} matrix - Dataset description.
 * @property {Object} ring - Central-ring GeoJSON FeatureCollection.
 * @property {SearchParameters} defaults - Valid initial form values.
 * @property {GraphStatusPayload} status - Current dataset state.
 *
 * @typedef {Object} BrowserState
 * @property {PointMetadata[]} points - Loaded locations.
 * @property {Map<string, PointMetadata>} byId - Marker lookup.
 * @property {string | null} runId - Current run ID.
 * @property {boolean} active - Whether computation is running.
 * @property {boolean} ready - Whether location metadata loaded.
 * @property {boolean} graphReady - Whether road data is ready.
 * @property {string | null} [graphError] - Dataset initialization failure.
 * @property {number} generation - Prevents stale updates from a replaced run.
 * @property {SearchParameters | null} params - Inputs for the displayed run.
 * @property {boolean} mapReady - Whether custom map layers exist.
 * @property {boolean} initialFit - Whether the initial location bounds were set.
 * @property {RouteSnapshot | null} result - The completed route displayed.
 * @property {boolean} guideOpen - Whether the final itinerary is visible.
 * @property {number} guideStopIndex - Selected final-route stop, zero-based.
 * @property {number | null} roadStepIndex - Selected road instruction.
 * @property {string | null} markerSelection - Current endpoint signature.
 * @property {Object} [ring] - Central-ring GeoJSON.
 */
export {};
