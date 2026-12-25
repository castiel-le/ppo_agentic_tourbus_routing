"""Tests for road widths, turn instructions, geo helpers, and Dijkstra baseline."""

import csv

import numpy as np
import pandas as pd

from backend.core.config.poi_scoring import bayesian_poi_score, score_pois
from backend.core.graph.loader import parse_width_m, road_instructions, road_widths
from backend.core.ppo.solver import find_route
from backend.core.utils.geo import haversine_m, normalize_road_name, point_in_polygon


def test_bayesian_poi_scoring():
    s = bayesian_poi_score(4.5, 1000, mean_rating=4.2, min_reviews=500)
    assert abs(s - (1000 / 1500 * 4.5 + 500 / 1500 * 4.2)) < 1e-9
    scores = score_pois([4.8, 4.2], [100, 1000])
    assert len(scores) == 2 and all(4.0 <= x <= 5.0 for x in scores)


def test_parse_width_m_conservative_for_45_seat_bus():
    assert parse_width_m("7,5") == 7.5
    assert parse_width_m("2 x 10,5") == 21.0
    assert parse_width_m("2x10.5") == 21.0
    assert parse_width_m("3.5 & 6") == 3.5
    assert parse_width_m("3,0-5,0") == 3.0
    assert parse_width_m("7.5; 3.5; 5.5;") == 3.5
    assert parse_width_m("") is None


def test_geo_helpers():
    assert haversine_m(16.05, 108.20, 16.05, 108.20) == 0.0
    assert 1000 < haversine_m(16.05, 108.20, 16.06, 108.20) < 1200
    square = [(0, 0), (0, 1), (1, 1), (1, 0)]
    assert point_in_polygon(0.5, 0.5, square)
    assert not point_in_polygon(1.5, 0.5, square)
    assert normalize_road_name("Đường Nguyễn Văn Linh") == "nguyễn văn linh"
    assert normalize_road_name("Đường tỉnh 609") == "đường tỉnh 609"


def test_dijkstra_baseline_and_width_reporting(tmp_path):
    nodes = pd.DataFrame(
        [
            (0, 16.0, 108.0),
            (1, 16.0, 108.001),
            (2, 16.001, 108.001),
            (3, 16.0, 108.002),
        ],
        columns=["node_idx", "lat", "lon"],
    )
    edges = pd.DataFrame(
        [
            (0, 1, "narrow", 100),
            (1, 3, "narrow", 100),
            (0, 2, "wide", 150),
            (2, 3, "wide", 150),
        ],
        columns=["from_idx", "to_idx", "road_name", "length_m"],
    )
    nodes.to_parquet(tmp_path / "nodes.parquet")
    edges.to_parquet(tmp_path / "edges.parquet")
    with (tmp_path / "widths.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Tên đường", "Chiều rộng mặt (m)"])
        writer.writeheader()
        writer.writerows(
            [
                {"Tên đường": "narrow", "Chiều rộng mặt (m)": "4"},
                {"Tên đường": "wide", "Chiều rộng mặt (m)": "8"},
            ]
        )
    points = [
        {"id": "A", "name": "A", "lat": 16.0, "lon": 108.0, "kind": "hub", "score": 0},
        {"id": "B", "name": "B", "lat": 16.0, "lon": 108.002, "kind": "hub", "score": 0},
        {"id": "P", "name": "P", "lat": 16.001, "lon": 108.001, "kind": "poi", "score": 3},
    ]
    result = find_route(
        tmp_path / "nodes.parquet",
        tmp_path / "edges.parquet",
        tmp_path / "widths.csv",
        points,
        "A",
        "B",
        algorithm="dijkstra",
    )
    assert result["distance_km"] == 0.2
    assert result["collected"] == []
    assert result["score"] == 0
    assert result["narrow_m"] == 200
    assert [(step["road"], step["distance_m"]) for step in result["instructions"]] == [
        ("narrow", 200)
    ]


def test_multi_segment_widths_use_conservative_minimum(tmp_path):
    file = tmp_path / "widths.csv"
    file.write_text(
        'Tên đường,Chiều rộng mặt (m)\nA,4\nA,8\nB,3.5 & 6\nC,5.5\nD,"2 x 10,5"\nE,\n',
        encoding="utf-8",
    )
    assert road_widths(file) == {"a": 4.0, "b": 3.5, "c": 5.5, "d": 21.0}


def test_directions_group_road_edges_and_estimate_turns():
    coords = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [3.0, 1.0]]
    edges = [
        (100.0, None, "First"),
        (80.0, None, "First"),
        (60.0, None, "Second"),
        (50.0, None, "Unnamed road"),
    ]
    steps = road_instructions(coords, edges, np.array([10.0, 10.0]))
    assert [s["action"] for s in steps] == [
        "Start on",
        "Turn left onto",
        "Turn right onto",
    ]
    assert [s["distance_m"] for s in steps] == [180.0, 60.0, 50.0]
    assert steps[1]["coordinate"] == [2.0, 0.0]
    assert steps[0]["coordinates"] == coords[:3]
    assert steps[1]["coordinates"] == coords[2:4]
    assert steps[2]["coordinates"] == coords[3:]
