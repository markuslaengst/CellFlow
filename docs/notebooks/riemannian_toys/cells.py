"""Helpers for Riemannian flow matching on real single-cell data in a few genes.

Used by ``riemannian_eb_genes_example.ipynb``: loading a gene view of an AnnData time course,
a stratified, group-aware train/validation/test split, the graph construction set, a
domain description without an analytic manifold, metrics and 3-D plots.

The data, domain and metric helpers live in :mod:`cellflow.data`, :mod:`cellflow.preprocessing`
and :mod:`cellflow.metrics`; they are re-exported here under their old names.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Moved to cellflow; re-exported under the names the notebooks use.
from cellflow.data._views import (  # noqa: F401
    SPLITS,
    find_genes,
    gene_view,
    split_table,
    stratified_group_split,
    unique_points,
)
from cellflow.metrics._distributions import (  # noqa: F401
    distribution_metrics,
    energy_distance_squared,
    metric_table,
    path_metrics,
    wasserstein_2,
)
from cellflow.preprocessing._support import CellCloud  # noqa: F401


# Models ------------------------------------------------------------------------------------------
def predict_cells(model, starts):
    """Push any start cells through ``solver.predict`` with the single target condition.

    Uses the same inference state, condition and Tsit5 settings as ``CellFlow.predict``, but
    accepts cells that are not the control cells of the training AnnData (e.g. held-out cells).
    """
    from riemannian_toys.flows import inference_inputs

    _, condition, _ = inference_inputs(model)
    predicted = np.asarray(model.solver.predict(np.asarray(starts, dtype=np.float32), condition))
    assert predicted.shape == np.shape(starts) and np.all(np.isfinite(predicted))
    return predicted


def exact_rfm_paths(models, cloud, starts, target, final_time, steps, max_velocity_norm=None):
    """Euler paths of the exact RFM field ``u_t(x | x_1)`` towards one target, per kernel profile.

    Every step is ``x ← max(x + h u_t(x), 0)``. Returns ``(paths, table)``; paths have shape
    ``(steps + 1, n_starts, d)``.
    """
    from cellflow.ode_solver import RFMInterpolation
    from riemannian_toys.kernels import integrate_euler_paths, spectral_distance_trace

    paths, rows = {}, []
    for name, model in models.items():
        interpolator = RFMInterpolation(model, projection_fn=cloud.project, max_velocity_norm=max_velocity_norm)
        path, proposed = integrate_euler_paths(interpolator, starts, target, final_time, steps)
        if not np.all(np.isfinite(path)):
            raise ValueError(f"Non-finite exact RFM paths for {name}.")
        errors = np.linalg.norm(path[-1] - target, axis=1)
        distances = spectral_distance_trace(model, path, target)
        paths[name] = path
        rows.append({
            "kernel": name,
            "mean_final_error": errors.mean(),
            "max_final_error": errors.max(),
            "mean_relative_error": np.mean(errors / np.maximum(np.linalg.norm(path[0] - target, axis=1), 1e-12)),
            "mean_final_relative_biharmonic": np.mean(distances[-1] / np.maximum(distances[0], 1e-12)),
            "mean_path_length": np.linalg.norm(np.diff(path, axis=0), axis=-1).sum(axis=0).mean(),
            "mean_straight_distance": np.linalg.norm(path[0] - target, axis=1).mean(),
            "max_support_ratio": cloud.support_ratio(np.swapaxes(path, 0, 1)).max(),
            "clipped_step_fraction": float(np.mean(np.any(proposed < 0, axis=-1))),
        })
    return paths, pd.DataFrame(rows).set_index("kernel")


# Plotting ----------------------------------------------------------------------------------------
TIME_CMAP = "viridis"
PAIRS = ((0, 1), (0, 2), (1, 2))


def _short(gene):
    return gene.split(" ")[0]


def plot_gene_view(points, time, genes, title, background=None, max_points=6000, seed=0, s=3):
    """A 3-D scatter and the three pairwise projections, coloured by time."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(points))[:max_points]
    points, time = np.asarray(points)[ids], np.asarray(time)[ids]
    fig = plt.figure(figsize=(17, 4.2))
    kw = {"c": time, "cmap": TIME_CMAP, "s": s, "alpha": 0.5, "vmin": 0.0, "vmax": 1.0, "rasterized": True}
    ax = fig.add_subplot(1, 4, 1, projection="3d")
    ax.scatter(*points.T, **kw)
    ax.set(xlabel=_short(genes[0]), ylabel=_short(genes[1]), zlabel=_short(genes[2]))
    for panel, (a, b) in enumerate(PAIRS, start=2):
        ax = fig.add_subplot(1, 4, panel)
        if background is not None:
            ax.scatter(background[:, a], background[:, b], s=2, c="lightgrey", alpha=0.3, rasterized=True)
        image = ax.scatter(points[:, a], points[:, b], **kw)
        ax.set(xlabel=_short(genes[a]), ylabel=_short(genes[b]))
    fig.colorbar(image, ax=ax, label="experimental time")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_time_trends(points, time, genes, title="Expression against time"):
    levels = np.unique(time)
    jitter = np.random.default_rng(0).uniform(-0.05, 0.05, len(time))
    fig, axes = plt.subplots(1, len(genes), figsize=(4.2 * len(genes), 3.4))
    for j, ax in enumerate(np.atleast_1d(axes)):
        ax.scatter(time + jitter, points[:, j], c=time, cmap=TIME_CMAP, s=2, alpha=0.25, rasterized=True)
        ax.plot(levels, [points[time == t, j].mean() for t in levels], "k-o", ms=4)
        ax.set(title=_short(genes[j]), xlabel="experimental time", ylabel="log expression")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_spectral_coordinates(psi, time, n_coordinates=3, title="Biharmonic coordinates of the graph points"):
    """Leading weighted spectral coordinates against each other, coloured by time."""
    fig, axes = plt.subplots(1, n_coordinates, figsize=(4.6 * n_coordinates, 4))
    pairs = [(i, j) for i in range(n_coordinates) for j in range(i + 1, n_coordinates)][:n_coordinates]
    for ax, (i, j) in zip(np.atleast_1d(axes), pairs, strict=False):
        image = ax.scatter(psi[:, i], psi[:, j], c=time, cmap=TIME_CMAP, s=3, alpha=0.6, vmin=0, vmax=1,
                           rasterized=True)
        ax.set(xlabel=rf"$\Psi_{{{i + 1}}}$", ylabel=rf"$\Psi_{{{j + 1}}}$")
    fig.colorbar(image, ax=ax, label="mean experimental time of the point")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_clouds(background, clouds, genes, title, max_points=1500, seed=0):
    """Pairwise projections of several point clouds over a grey background cloud.

    ``clouds`` maps a label to ``(points, scatter_kwargs)``.
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (a, b) in zip(axes, PAIRS, strict=True):
        ax.scatter(background[:, a], background[:, b], s=2, c="lightgrey", alpha=0.35, rasterized=True)
        for label, (points, kwargs) in clouds.items():
            points = np.asarray(points)
            ids = rng.permutation(len(points))[:max_points]
            ax.scatter(points[ids, a], points[ids, b], label=label, **{"s": 4, "alpha": 0.5, **kwargs})
        ax.set(xlabel=_short(genes[a]), ylabel=_short(genes[b]))
    axes[0].legend(fontsize=8, markerscale=3)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_paths(background, background_time, trajectories, times, genes, title, colors=None, axes=None):
    """Pairwise projections of learned paths (start: circle, end: cross) over the graph points."""
    trajectories = {"paths": trajectories} if not isinstance(trajectories, dict) else trajectories
    colors = colors or dict.fromkeys(trajectories, "tab:red")
    fig, axes = plt.subplots(len(trajectories), 3, figsize=(16, 4.4 * len(trajectories)), squeeze=False)
    background = np.asarray(background)
    low, high = background.min(axis=0) - 1.5, background.max(axis=0) + 1.5  # diverging paths leave the frame
    for row, (name, paths) in zip(axes, trajectories.items(), strict=True):
        n_off = int(np.sum(np.any((np.asarray(paths) < low) | (np.asarray(paths) > high), axis=(1, 2))))
        for ax, (a, b) in zip(row, PAIRS, strict=True):
            ax.set(xlim=(low[a], high[a]), ylim=(low[b], high[b]))
            ax.scatter(background[:, a], background[:, b], c=background_time, cmap=TIME_CMAP, s=2, alpha=0.25,
                       vmin=0, vmax=1, rasterized=True)
            for path in np.asarray(paths):
                ax.plot(path[:, a], path[:, b], color=colors[name], lw=1.1, alpha=0.8)
                ax.scatter(*path[0, [a, b]], marker="o", s=22, color=colors[name], edgecolors="black", zorder=3)
                ax.scatter(*path[-1, [a, b]], marker="x", s=30, color="black", zorder=3)
            ax.set(xlabel=_short(genes[a]), ylabel=_short(genes[b]))
        row[0].set_title(name + (f" ({n_off} path(s) leave the frame)" if n_off else ""), loc="left")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_metric_bars(table, metrics, colors, title=None):
    """One bar panel per metric; rows of ``table`` are models (or other clouds)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 3.6))
    for ax, (column, label) in zip(np.atleast_1d(axes), metrics, strict=True):
        values = table[column]
        ax.bar(range(len(values)), values, color=[colors.get(name, "tab:gray") for name in values.index])
        ax.set_xticks(range(len(values)), values.index, rotation=35, ha="right", fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.2)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()
