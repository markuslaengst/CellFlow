"""Distances between point clouds without a pairing, and support diagnostics of clouds and paths.

The support diagnostics take a :class:`~cellflow.preprocessing.CellCloud`, the kernel support of the
graph that defines the geometry.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

__all__ = ["distribution_metrics", "energy_distance_squared", "metric_table", "path_metrics", "wasserstein_2"]


def energy_distance_squared(samples, reference):
    """Squared energy distance ``2 E|X - Y| - E|X - X'| - E|Y - Y'|`` between two clouds (V-statistic)."""
    samples, reference = np.asarray(samples, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    energy = 2 * cdist(samples, reference).mean() - cdist(samples, samples).mean() - cdist(reference, reference).mean()
    return float(max(energy, 0.0))


def wasserstein_2(samples, reference, max_points=1500, seed=0):
    """Empirical W2 by exact assignment between equal-size uniform subsamples of at most ``max_points``."""
    rng = np.random.default_rng(seed)
    n = min(len(samples), len(reference), max_points)
    a = np.asarray(samples)[rng.choice(len(samples), n, replace=False)]
    b = np.asarray(reference)[rng.choice(len(reference), n, replace=False)]
    cost = cdist(a, b, "sqeuclidean")
    rows, cols = linear_sum_assignment(cost)
    return float(np.sqrt(cost[rows, cols].mean()))


def distribution_metrics(samples, reference, cloud, wasserstein_max_points=1500):
    """Distribution distances to ``reference`` (no pairing assumed) and support diagnostics."""
    samples = np.asarray(samples)
    return {
        "energy_distance_squared": energy_distance_squared(samples, reference),
        "wasserstein_2": wasserstein_2(samples, reference, max_points=wasserstein_max_points),
        "mean_error_to_target": float(np.linalg.norm(samples.mean(axis=0) - np.asarray(reference).mean(axis=0))),
        "unsupported_fraction": float(np.mean(~cloud.contains(samples))),
        "negative_expression_fraction": cloud.negative_fraction(samples),
        "median_distance_to_graph": float(np.median(cloud.nearest_distance(samples))),
        "diverged_fraction": cloud.diverged_fraction(samples),
    }


def metric_table(clouds, reference, cloud, **kwargs):
    """:func:`distribution_metrics` of every cloud in ``clouds`` (name → points), one row each."""
    return pd.DataFrame({name: distribution_metrics(samples, reference, cloud, **kwargs)
                         for name, samples in clouds.items()}).T


def path_metrics(cloud, trajectories):
    """Path diagnostics: length, support and non-negativity along the saved states, shape ``(n, n_times, d)``."""
    trajectories = np.asarray(trajectories)
    supported = cloud.contains(trajectories)
    return {
        "mean_path_length": float(np.linalg.norm(np.diff(trajectories, axis=1), axis=-1).sum(axis=1).mean()),
        "paths_leaving_support": float(np.mean(~supported.all(axis=1))),
        "fraction_saved_points_supported": float(supported.mean()),
        "max_support_ratio": float(cloud.support_ratio(trajectories).max()),
        "paths_with_negative_expression": float(np.mean(np.any(trajectories < -1e-6, axis=(1, 2)))),
        "median_distance_to_graph": float(np.median(cloud.nearest_distance(trajectories))),
    }
