"""Per-view geometry: graph points, kernel parameters and fit, graph diagnostics, the RFM speed cap and the reference fields."""

import dataclasses
import logging
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from cellflow.data._views import SPLITS, unique_points
from cellflow.ode_solver._paths import integrate_euler_paths
from cellflow.ode_solver._rfm_interpolation import RFMInterpolation
from cellflow.preprocessing._cknn_selection import select_cknn_parameters
from cellflow.preprocessing._graph_diagnostics import (
    backdrop_edges,
    lost_support_edges,
    strongest_edges,
    support_graph,
)
from cellflow.preprocessing._kernels import SymmetricBandwidthKernel
from cellflow.preprocessing._spectral_fit import fit_kernel_nystroem
from cellflow.preprocessing._support import CellCloud

__all__ = [
    "ViewGeometry",
    "fit_view_geometry",
    "graph_construction_ids",
    "graph_overview",
    "graph_points",
    "geometry_row",
    "mean_pair_distance",
    "reference_fields",
    "resolve_kernel",
    "velocity_cap",
]

logger = logging.getLogger(__name__)


@dataclass
class ViewGeometry:
    """The fitted geometry of one view: graph points, Nyström extension, kernel support and RFM settings."""

    points: np.ndarray
    point_time: np.ndarray
    fit: object
    cloud: CellCloud
    projection_fn: object
    mean_distance: np.floating
    velocity_cap: float | None

    @property
    def nystroem(self):
        return self.fit.model


def graph_construction_ids(split, max_cells, seed):
    """Indices of ``max_cells`` training cells drawn without replacement (sorted)."""
    train_ids = np.flatnonzero(np.asarray(split) == "train")
    ids = np.random.default_rng(seed).choice(train_ids, min(max_cells, len(train_ids)), replace=False)
    return np.sort(ids)


def graph_points(X, time, ids):
    """Distinct points among ``X[ids]`` and the mean time of the cells at each point."""
    points, counts, inverse = unique_points(X[ids])
    return points, np.bincount(inverse, weights=time[ids]) / counts


def resolve_kernel(kernel, points):
    """``kernel`` with its ``auto`` parameters chosen for ``points``, and the selection (or :obj:`None`).

    Uses :func:`~cellflow.preprocessing.select_cknn_parameters` with ``kernel.selection``. Raises
    :class:`ValueError` if a fixed ``delta`` leaves the graph disconnected.
    """
    if not kernel.is_auto:
        return kernel, None
    s = kernel.selection
    selection = select_cknn_parameters(
        points, kernel.profile, density_k=kernel.density_k, delta=kernel.delta, sigma=kernel.sigma,
        density_k_candidates=s.density_k_candidates, subsample_fraction=s.subsample_fraction,
        n_subsamples=s.n_subsamples, min_link_weight=s.min_link_weight, margin=s.margin, seed=s.seed,
    )
    sigma = None if selection.sigma is None else float(selection.sigma)
    return dataclasses.replace(kernel, density_k=selection.density_k, delta=selection.delta, sigma=sigma), selection


def graph_overview(points, point_time, kernel, per_node=4):
    """The kernel graph of ``points`` for drawing, and its summary.

    Returns
    -------
    ``(arrays, row, meta)``: the graph points, each node's ``per_node`` heaviest edges with their
    weights, the CkNN support edges whose weight is zero, the connected component and degree of
    every node (keys ``"graph/..."``); a table row with the graph's size, connectivity and weights;
    and the bandwidth (``fixed_gaussian`` only), number of components and edges.
    """
    support = {"density_k": kernel.density_k, "delta": kernel.delta}
    sbk = SymmetricBandwidthKernel(points, profile=kernel.profile, sigma=kernel.sigma, **support)
    graph = sbk.graph()
    lost_a, lost_b = lost_support_edges(graph, support_graph(points, **support))
    n_components, component = connected_components(graph, directed=False)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    a, b, w = strongest_edges(graph, per_node)
    row = {
        "nodes": len(points), "edges": graph.nnz // 2, "zero-weight support edges": len(lost_a),
        "components": n_components, "density_k": kernel.density_k, "delta": kernel.delta,
        **({"sigma": sbk.sigma} if kernel.profile == "fixed_gaussian" else {}),
        "min degree": degree.min(), "median degree": np.median(degree),
        "nodes with degree < 1e-3": int((degree < 1e-3).sum()),
        "median edge weight": float(np.median(graph.data)), "drawn edges": len(a),
    }
    arrays = {
        "graph/points": points, "graph/point_time": point_time,
        "graph/edges": np.c_[a, b], "graph/edge_weights": w, "graph/lost_edges": np.c_[lost_a, lost_b],
        "graph/component": component, "graph/degree": degree,
    }
    meta = {"sigma": float(sbk.sigma) if kernel.profile == "fixed_gaussian" else None,
            "density_k": int(kernel.density_k), "delta": float(kernel.delta),
            "n_components": int(n_components), "n_edges": int(graph.nnz // 2)}
    return arrays, row, meta


def fit_view_geometry(points, kernel):
    """Fit the kernel graph and Nyström extension; raises :class:`ValueError` if the graph is disconnected."""
    return fit_kernel_nystroem(
        points, kernel.profile, density_k=kernel.density_k, delta=kernel.delta, n_modes=kernel.n_modes,
        laplacian_type=kernel.laplacian_type, spectral_weight_type=kernel.spectral_weight_type, sigma=kernel.sigma,
    )


def mean_pair_distance(source, target, n_pairs, seed):
    """Mean distance between ``n_pairs`` independently drawn source and target cells (a NumPy scalar)."""
    rng = np.random.default_rng(seed)
    pairs = np.linalg.norm(source[rng.integers(len(source), size=n_pairs)]
                           - target[rng.integers(len(target), size=n_pairs)], axis=1)
    return pairs.mean()


def velocity_cap(rfm, mean_distance):
    """RFM speed cap: ``rfm.max_velocity_norm`` if set, else ``rfm.velocity_cap_factor × mean_distance``, else none."""
    if rfm.max_velocity_norm is not None:
        return float(rfm.max_velocity_norm)
    if rfm.velocity_cap_factor is not None:
        return float(rfm.velocity_cap_factor * mean_distance)
    return None


def geometry_row(geometry, X, split, kernel, n_source, n_target, source_time, target_time):
    """Graph, spectral and support diagnostics of a fitted view, as a table row."""
    psi = np.asarray(geometry.nystroem.Psi)
    n_coordinates = min(3, psi.shape[1])
    fit = geometry.fit.diagnostics
    return {
        "distinct graph points": len(geometry.points),
        **{key: fit[key] for key in ("edges", "components", "min_degree", "median_degree", "lambda_2",
                                     "lambda_2_over_lambda_3", "leading_coordinate_share")},
        **{f"|spearman(Psi_{k + 1}, time)|": abs(spearmanr(psi[:, k], geometry.point_time)[0])
           for k in range(n_coordinates)},
        **{f"{name} cells in support": float(geometry.cloud.contains(X[np.asarray(split) == name]).mean())
           for name in SPLITS},
        "training source cells": n_source,
        "training target cells": n_target,
        f"mean distance t={source_time:g} to t={target_time:g} cells": float(geometry.mean_distance),
        "RFM velocity cap": geometry.velocity_cap if geometry.velocity_cap is not None else np.nan,
        **({"kernel sigma": float(geometry.fit.kernel.sigma)} if kernel.profile == "fixed_gaussian" else {}),
    }


def _medoid(points):
    return points[cdist(points, points).mean(axis=1).argmin()]


def reference_fields(geometry, time_levels, source_time, target_time, evaluation, clip):
    """The pair ``(x0, x1)``, both reference fields towards ``x1`` at ``t=0``, and their integral curves.

    ``x0`` and ``x1`` are the medoids of the graph points at the source and the target time. The
    fields are evaluated at ``evaluation.field_points_per_time`` graph points per time point.
    Paths start from ``x0`` and ``evaluation.reference_starts`` further source graph points: the
    straight line (Euclidean FM) and Euler steps of the exact RFM field (clipped like training).

    Returns
    -------
    ``(arrays, row)`` with keys ``"reference/..."`` and a table row of path and field diagnostics.
    """
    points, point_time = geometry.points, geometry.point_time
    at = {t: points[np.isclose(point_time, t)] for t in time_levels}
    x0, x1 = _medoid(at[source_time]), _medoid(at[target_time])
    rng = np.random.default_rng(evaluation.field_seed)
    field_points = np.vstack([
        at[t][rng.choice(len(at[t]), min(evaluation.field_points_per_time, len(at[t])), replace=False)]
        for t in time_levels if len(at[t])
    ])

    interpolator = RFMInterpolation(geometry.nystroem, projection_fn=geometry.projection_fn,
                                    max_velocity_norm=geometry.velocity_cap)
    F = jnp.asarray(field_points)
    u_rfm = np.asarray(jax.jit(interpolator.u_t)(F, jnp.broadcast_to(jnp.asarray(x1), F.shape), 0.0))
    u_fm = x1[None, :] - field_points

    sources = at[source_time]
    n_others = min(evaluation.reference_starts, len(sources))
    others = sources[np.random.default_rng(evaluation.reference_start_seed).choice(len(sources), n_others, replace=False)]
    starts = np.vstack([x0[None, :], others])
    path, proposed = integrate_euler_paths(interpolator, starts, x1, evaluation.reference_final_time,
                                           evaluation.reference_steps)
    times = np.linspace(0.0, evaluation.reference_final_time, evaluation.reference_steps + 1)
    rfm_paths = np.swapaxes(path, 0, 1)
    fm_paths = starts[:, None, :] + times[None, :, None] * (x1 - starts)[:, None, :]
    edge_a, edge_b = backdrop_edges(geometry.cloud.kernel.graph(), points)

    rfm_length = np.linalg.norm(np.diff(rfm_paths, axis=1), axis=-1).sum(axis=1)
    fm_length = np.linalg.norm(np.diff(fm_paths, axis=1), axis=-1).sum(axis=1)
    speed_rfm, speed_fm = np.linalg.norm(u_rfm, axis=1), np.linalg.norm(u_fm, axis=1)
    cap = geometry.velocity_cap
    row = {
        "x0": np.round(x0, 2).tolist(), "x1": np.round(x1, 2).tolist(),
        "pair: RFM path length": rfm_length[0], "pair: straight length": fm_length[0],
        f"pair: RFM end error (t={evaluation.reference_final_time:g})": float(np.linalg.norm(rfm_paths[0, -1] - x1)),
        f"{len(starts)} paths: mean RFM/straight length": float(np.mean(rfm_length / fm_length)),
        f"{len(starts)} paths: mean RFM end error": float(np.linalg.norm(rfm_paths[:, -1] - x1, axis=1).mean()),
        "RFM paths: max support ratio": float(geometry.cloud.support_ratio(rfm_paths).max()),
        "straight paths: max support ratio": float(geometry.cloud.support_ratio(fm_paths).max()),
        "RFM paths: clipped steps": float(np.mean(np.any(proposed < 0, axis=-1))) if clip else np.nan,
        "field: median speed RFM / FM": float(np.median(speed_rfm) / np.median(speed_fm)),
        "field: points at the RFM speed cap": float(np.mean(speed_rfm >= 0.999 * cap)) if cap is not None else np.nan,
        "field: median cosine(RFM, FM)": float(np.median(np.sum(u_rfm * u_fm, axis=1)
                                                         / np.maximum(speed_rfm * speed_fm, 1e-12))),
    }
    arrays = {
        "reference/x0": x0, "reference/x1": x1, "reference/field_points": field_points,
        "reference/u_rfm": u_rfm, "reference/u_fm": u_fm, "reference/times": times,
        "reference/rfm_paths": rfm_paths, "reference/fm_paths": fm_paths,
        "reference/backdrop_edges": np.c_[edge_a, edge_b],
    }
    return arrays, row
