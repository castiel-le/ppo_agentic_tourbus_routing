"""Bayesian POI weighting utility used to score tourist attractions from ratings & review counts."""

from __future__ import annotations

from collections.abc import Sequence


def bayesian_poi_score(
    rating: float,
    review_count: int,
    *,
    mean_rating: float,
    min_reviews: float,
) -> float:
    """Compute Bayesian weighted POI score: ``(v / (v + m)) * R + (m / (v + m)) * C``."""
    v = max(float(review_count), 0.0)
    m = max(float(min_reviews), 0.0)
    if v + m <= 0.0:
        return float(rating)
    return (v / (v + m)) * float(rating) + (m / (v + m)) * float(mean_rating)


def score_pois(
    ratings: Sequence[float],
    review_counts: Sequence[int],
    *,
    min_reviews: float | None = None,
) -> list[float]:
    """Compute Bayesian scores across a list of POIs using the mean rating and mean review count."""
    if len(ratings) != len(review_counts):
        raise ValueError("ratings and review_counts must have equal length")
    if not ratings:
        return []
    mean_rating = sum(float(r) for r in ratings) / len(ratings)
    m = (
        float(min_reviews)
        if min_reviews is not None
        else sum(max(int(v), 0) for v in review_counts) / len(review_counts)
    )
    return [
        round(
            bayesian_poi_score(r, v, mean_rating=mean_rating, min_reviews=m),
            3,
        )
        for r, v in zip(ratings, review_counts)
    ]
