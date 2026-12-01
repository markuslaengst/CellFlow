"""Figures of a scenario comparison (:mod:`cellflow.experiments`) in a 3-D view.

Every ``plot_*`` function takes a :class:`~cellflow.experiments.ViewResults`, draws one figure and
returns it; nothing is recomputed except axis limits and random subsamples for drawing.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize, to_rgba
from mpl_toolkits.mplot3d.art3d import Line3DCollection

__all__ = [
    "VIEW_ANGLES",
    "axis_limits",
    "plot_kernel_graph",
    "plot_learned_fields",
    "plot_learned_paths",
    "plot_loss_panels",
    "plot_predictions",
    "plot_reference_fields",
    "plot_reference_paths",
    "plot_time_course",
    "plot_training_losses",
]

VIEW_ANGLES = ((20, -60), (20, 30), (20, 120), (80, -90))
"""(elevation, azimuth) of the four-angle figures: three azimuths at 20° elevation and one near-top view."""

WEIGHT_NORM = Normalize(-6.0, 0.0, clip=True)
"""log10 edge weight; weights below 1e-6 are drawn in the lightest grey."""

COMPONENT_COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive",
                    "tab:cyan", "black")
"""Connected components, largest first (tab10 without red: red marks the support edges lost to underflow)."""

SPLIT_NAMES = {"train": "training", "val": "validation", "test": "test"}


# Axes --------------------------------------------------------------------------------------------
def axis_limits(X, quantiles=(0.002, 0.998), pad=0.04):
    """Axis limits covering the central quantiles of ``X`` with a margin, and the largest extent."""
    lo, hi = np.quantile(X, quantiles[0], axis=0), np.quantile(X, quantiles[1], axis=0)
    margin = pad * (hi - lo)
    return list(zip(lo - margin, hi + margin, strict=True)), float((hi - lo).max())


def _bounding_limits(*arrays, pad=0.03):
    # every point inside the box: 3-D lines are not clipped to the axes
    dim = np.shape(arrays[0])[-1]
    span = np.vstack([np.asarray(a).reshape(-1, dim) for a in arrays])
    lo, hi = span.min(axis=0), span.max(axis=0)
    return list(zip(lo - pad * (hi - lo), hi + pad * (hi - lo), strict=True))


def _time_norm(view):
    return Normalize(float(np.min(view.time)), float(np.max(view.time)))


def _setup_axes(ax, lims, labels, elev=22, azim=-60, hide_z_ticks=False):
    ax.set(xlim=lims[0], ylim=lims[1], zlim=lims[2])
    for setter, label in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), labels, strict=True):
        setter(label, labelpad=-1)
    ax.tick_params(labelsize=7, pad=0)
    ax.view_init(elev=elev, azim=azim)
    if hide_z_ticks and elev >= 60:  # near-top view: the vertical axis is foreshortened
        ax.set_zticklabels([])


def _time_colorbar(fig, axes, norm, label="experimental time (cells)"):
    fig.colorbar(ScalarMappable(norm, "viridis"), ax=axes, shrink=0.45, pad=0.02, label=label)


def _add_edges(ax, points, a, b, colors, linewidth=0.4, alpha=0.6):
    ax.add_collection3d(Line3DCollection(np.stack([points[a], points[b]], axis=1), colors=colors,
                                         linewidths=linewidth, alpha=alpha))


def _require_fitted(view):
    if not view.fitted:
        raise ValueError(f"{view.name}: the geometry was not fitted ({view.meta.get('drop_reason')}).")


# Drawing helpers ---------------------------------------------------------------------------------
def _arrow_scale(fields, extent, frac=0.07):
    # the 90th-percentile speed is drawn as frac × the plot extent
    speeds = np.concatenate([np.linalg.norm(v, axis=1) for v in fields])
    return frac * extent / max(float(np.quantile(speeds, 0.9)), 1e-12)


def _draw_arrows(ax, points, velocities, scale, extent, color="black", max_frac=0.14):
    a = velocities * scale
    length = np.linalg.norm(a, axis=1, keepdims=True)
    a = a * np.minimum(1.0, max_frac * extent / np.maximum(length, 1e-12))
    ax.quiver(*points.T, *a.T, length=1.0, normalize=False, arrow_length_ratio=0.3, color=color, linewidth=0.7,
              alpha=0.85, zorder=3)


def _draw_graph(ax, view, norm, edge_alpha=0.35, node_alpha=0.2):
    # translucent backdrop: each node's heaviest edges plus the minimum spanning tree (grey) and the nodes by time.
    # The axes need computed_zorder=False, so that arrows (zorder 3), paths (4) and markers (5) stay on top.
    points, point_time = view.arrays["graph/points"], view.arrays["graph/point_time"]
    a, b = view.arrays["reference/backdrop_edges"].T
    ax.add_collection3d(Line3DCollection(np.stack([points[a], points[b]], axis=1), colors="dimgrey",
                                         linewidths=0.45, alpha=edge_alpha, zorder=1, rasterized=True))
    ax.scatter(*points.T, c=point_time, cmap="viridis", norm=norm, s=2, alpha=node_alpha, depthshade=False, zorder=2,
               rasterized=True)


def _draw_background(ax, view, norm, n_cells=3000, seed=0, alpha=0.06):
    ids = np.random.default_rng(seed).choice(len(view.X), min(n_cells, len(view.X)), replace=False)
    ax.scatter(*view.X[ids].T, c=view.time[ids], cmap="viridis", norm=norm, s=2, alpha=alpha, depthshade=False,
               rasterized=True)


def _mark_pair(ax, view):
    ax.scatter(*view.arrays["reference/x0"], marker="o", s=80, color="tab:blue", edgecolors="black", zorder=5,
               depthshade=False)
    ax.scatter(*view.arrays["reference/x1"], marker="*", s=220, color="tab:red", edgecolors="black", zorder=5,
               depthshade=False)


def _reference_limits(view):
    return _bounding_limits(view.arrays["graph/points"], view.arrays["reference/rfm_paths"],
                            view.arrays["reference/fm_paths"])


# Figures -----------------------------------------------------------------------------------------
def plot_time_course(view, n_cells=8000, seed=1):
    """All cells of a view from two angles, coloured by time, with the mean per time point (black)."""
    X, time, norm = view.X, view.time, _time_norm(view)
    lims, _ = axis_limits(X)
    day_means = np.vstack([X[np.isclose(time, t)].mean(0) for t in view.time_levels])
    ids = np.random.default_rng(seed).choice(len(time), min(n_cells, len(time)), replace=False)
    fig = plt.figure(figsize=(17, 6.6))
    axes = []
    for k, azim in enumerate((-60, 35)):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.scatter(*X[ids].T, c=time[ids], cmap="viridis", norm=norm, s=2, alpha=0.35, depthshade=False,
                   rasterized=True)
        ax.plot(*day_means.T, "k-o", ms=5, lw=2)
        _setup_axes(ax, lims, view.labels, azim=azim)
        axes.append(ax)
    fig.subplots_adjust(left=0.0, right=0.92, top=0.92, bottom=0.02, wspace=0.0)
    _time_colorbar(fig, axes, norm)
    fig.suptitle(f"{view.name}: {', '.join(view.labels)} ({view.unit}), all cells, two viewing angles")
    return fig


def plot_kernel_graph(view):
    """The kernel graph from four angles: nodes by time (top), and by component or degree (bottom).

    Each node draws its four heaviest edges, shaded by log10 weight. A disconnected graph shows its
    components and, in red, the CkNN support edges whose weight underflows to zero.
    """
    arrays, meta = view.arrays, view.meta
    points, point_time, degree = arrays["graph/points"], arrays["graph/point_time"], arrays["graph/degree"]
    a, b = arrays["graph/edges"].T
    lost_a, lost_b = arrays["graph/lost_edges"].T
    component, n_components = arrays["graph/component"], meta["n_components"]
    norm = _time_norm(view)
    edge_colors = plt.get_cmap("Greys")(0.2 + 0.8 * WEIGHT_NORM(np.log10(arrays["graph/edge_weights"])))
    lims = _bounding_limits(points)
    palette = ListedColormap(COMPONENT_COLORS)
    sizes = np.bincount(component)

    fig = plt.figure(figsize=(22, 11))
    top_axes, bottom_axes = [], []
    for c, (elev, azim) in enumerate(VIEW_ANGLES):
        ax = fig.add_subplot(2, 4, c + 1, projection="3d")
        _add_edges(ax, points, a, b, edge_colors)
        ax.scatter(*points.T, c=point_time, cmap="viridis", norm=norm, s=3, depthshade=False)
        _setup_axes(ax, lims, view.labels, elev, azim, hide_z_ticks=True)
        ax.set_title(f"elevation {elev}°, azimuth {azim}°", fontsize=10)
        top_axes.append(ax)

        ax = fig.add_subplot(2, 4, c + 5, projection="3d")
        if n_components > 1:
            rank = np.argsort(np.argsort(-sizes))  # 0 = largest component
            node_colors = np.array([palette(rank[k]) if rank[k] < len(COMPONENT_COLORS) else to_rgba("lightgrey")
                                    for k in component])
            _add_edges(ax, points, a, b, "lightgrey", alpha=0.3)
            _add_edges(ax, points, lost_a, lost_b, "red", linewidth=0.7, alpha=0.55)
            ax.scatter(*points.T, c=node_colors, s=4, depthshade=False)
        else:
            _add_edges(ax, points, a, b, "lightgrey", alpha=0.3)
            ax.scatter(*points.T, c=np.log10(degree), cmap="magma", s=3, depthshade=False)
        _setup_axes(ax, lims, view.labels, elev, azim, hide_z_ticks=True)
        bottom_axes.append(ax)

    fig.subplots_adjust(left=0.0, right=0.93, top=0.92, bottom=0.02, wspace=0.0, hspace=0.08)
    _time_colorbar(fig, top_axes, norm, label="experimental time (node)")
    if n_components > 1:
        order = np.argsort(-sizes)
        handles = [plt.Line2D([], [], ls="", marker="o", color=palette(r), label=f"component {r + 1}: {sizes[k]} nodes")
                   for r, k in enumerate(order[:min(len(COMPONENT_COLORS), n_components)])]
        handles.append(plt.Line2D([], [], color="red", label=f"zero-weight support edge ({len(lost_a)})"))
        bottom_axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)
    else:
        fig.colorbar(ScalarMappable(Normalize(np.log10(degree).min(), np.log10(degree).max()), "magma"),
                     ax=bottom_axes, shrink=0.45, pad=0.02, label="log10 degree (node)")
    sigma = f", σ = {meta['sigma']:.3f}" if meta.get("sigma") is not None else ""
    fig.suptitle(f"{view.name}: {meta['kernel_name']} graph{sigma} ({len(points)} nodes, {meta['n_edges']:,} edges; "
                 f"{len(a):,} drawn). Top: nodes by time. Bottom: "
                 + ("connected components and the support edges lost to underflow" if n_components > 1
                    else "node degree"),
                 fontsize=13)
    return fig


def plot_reference_fields(view):
    """The Euclidean FM and the RFM reference field towards ``x1`` at ``t=0``, and the reference paths to ``x1``."""
    _require_fitted(view)
    arrays, colors = view.arrays, view.meta["reference_colors"]
    norm = _time_norm(view)
    _, extent = axis_limits(view.X)
    graph_lims = _reference_limits(view)
    field_points = arrays["reference/field_points"]
    rfm_paths, fm_paths = arrays["reference/rfm_paths"], arrays["reference/fm_paths"]
    fig = plt.figure(figsize=(21, 6.4))
    axes = []
    panels = [(r"Euclidean FM: $u(x\,|\,x_1) = x_1 - x$", arrays["reference/u_fm"], fm_paths[0], colors["fm"]),
              (r"RFM: $u(x\,|\,x_1) = -d\,\nabla d\,/\,|\nabla d|^2$ (biharmonic $d$)", arrays["reference/u_rfm"],
               rfm_paths[0], colors["rfm"])]
    for k, (title, field, path, color) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d", computed_zorder=False)
        _draw_graph(ax, view, norm)
        _draw_arrows(ax, field_points, field, _arrow_scale([field], extent), extent)
        ax.plot(*path.T, color=color, lw=3, zorder=4)
        _mark_pair(ax, view)
        _setup_axes(ax, graph_lims, view.labels)
        ax.set_title(f"{title}\nmedian speed {np.median(np.linalg.norm(field, axis=1)):.2f}", fontsize=11)
        axes.append(ax)
    ax = fig.add_subplot(1, 3, 3, projection="3d", computed_zorder=False)
    _draw_graph(ax, view, norm)
    for i in range(len(rfm_paths)):
        lw = 3 if i == 0 else 1.2
        ax.plot(*fm_paths[i].T, color=colors["fm"], lw=lw, ls="--", zorder=4, label="straight (FM)" if i == 0 else None)
        ax.plot(*rfm_paths[i].T, color=colors["rfm"], lw=lw, zorder=4, label="RFM" if i == 0 else None)
        ax.scatter(*rfm_paths[i, 0], s=12, color="tab:blue", depthshade=False, zorder=4)
    _mark_pair(ax, view)
    _setup_axes(ax, graph_lims, view.labels)
    ax.set_title("Reference paths to $x_1$ (thick: from $x_0$)", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    axes.append(ax)
    fig.subplots_adjust(left=0.0, right=0.94, top=0.88, bottom=0.02, wspace=0.0)
    _time_colorbar(fig, axes, norm, label="experimental time (graph node)")
    fig.suptitle(f"{view.name}: reference vector fields towards $x_1$ at $t=0$ over the {view.meta['kernel_name']} "
                 "graph (blue circle $x_0$, red star $x_1$; arrow scale per panel)", fontsize=13)
    return fig


def plot_reference_paths(view):
    """The reference paths to ``x1`` over the kernel graph from four angles: RFM (top) and straight (bottom)."""
    _require_fitted(view)
    arrays, colors = view.arrays, view.meta["reference_colors"]
    norm = _time_norm(view)
    graph_lims = _reference_limits(view)
    n_paths = len(arrays["reference/rfm_paths"])
    fig = plt.figure(figsize=(22, 11))
    axes = []
    rows = [("RFM", arrays["reference/rfm_paths"], colors["rfm"], "-"),
            ("straight (FM)", arrays["reference/fm_paths"], colors["fm"], "--")]
    for r, (label, paths, color, ls) in enumerate(rows):
        for c, (elev, azim) in enumerate(VIEW_ANGLES):
            ax = fig.add_subplot(2, 4, 4 * r + c + 1, projection="3d", computed_zorder=False)
            _draw_graph(ax, view, norm, edge_alpha=0.45, node_alpha=0.25)
            for i, p in enumerate(paths):
                ax.plot(*p.T, color=color, lw=2.5 if i == 0 else 1.0, ls=ls, zorder=4)
                ax.scatter(*p[0], s=12, color="tab:blue", depthshade=False, zorder=4)
            _mark_pair(ax, view)
            _setup_axes(ax, graph_lims, view.labels, elev, azim, hide_z_ticks=True)
            ax.set_title(f"{label} · elevation {elev}°, azimuth {azim}°", fontsize=10, color=color)
            axes.append(ax)
    fig.subplots_adjust(left=0.0, right=0.93, top=0.92, bottom=0.02, wspace=0.0, hspace=0.08)
    _time_colorbar(fig, axes, norm, label="experimental time (graph node)")
    fig.suptitle(f"{view.name}: the {n_paths} reference paths to $x_1$ over the {view.meta['kernel_name']} graph "
                 "(thick: from $x_0$). Top: RFM. Bottom: straight (FM)", fontsize=13)
    return fig


def plot_loss_panels(losses, colors, title, window=25):
    """One training-loss panel per model, with a rolling mean over ``window`` iterations."""
    fig, axes = plt.subplots(1, len(losses), figsize=(5 * len(losses), 4), constrained_layout=True)
    for ax, (name, values) in zip(np.atleast_1d(axes), losses.items(), strict=True):
        ax.plot(values, alpha=0.3, color=colors[name], label="Training loss")
        ax.plot(pd.Series(values).rolling(window, min_periods=1).mean(), color="black", linewidth=1.2,
                label=f"{window}-step mean")
        ax.set(xlabel="Iteration", ylabel="Flow matching loss", title=name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    return fig


def plot_training_losses(view):
    """:func:`plot_loss_panels` of all models of a view."""
    _require_fitted(view)
    return plot_loss_panels(view.group("losses"), view.colors,
                            f"{view.name}: training losses (RFM and FM regress different targets; compare shapes)")


def plot_learned_fields(view):
    """``v_θ(t, x)`` of every model (columns) at every field time (rows), on the reference field points."""
    _require_fitted(view)
    fields, colors, times = view.group("learned_field"), view.colors, view.meta["field_times"]
    norm = _time_norm(view)
    lims, extent = axis_limits(view.X)
    field_points = view.arrays["reference/field_points"]
    n_models = len(fields)
    fig = plt.figure(figsize=(5.5 * n_models, 15.5 / 3 * len(times)))
    axes = []
    for r, t in enumerate(times):
        for c, (m, values) in enumerate(fields.items()):
            ax = fig.add_subplot(len(times), n_models, r * n_models + c + 1, projection="3d")
            _draw_background(ax, view, norm)
            v = values[r]
            _draw_arrows(ax, field_points, v, _arrow_scale([v], extent), extent, color=colors[m])
            _mark_pair(ax, view)
            _setup_axes(ax, lims, view.labels)
            ax.set_title(f"{m}, t = {t:g}\nmedian speed {np.median(np.linalg.norm(v, axis=1)):.2f}", fontsize=11,
                         color=colors[m])
            axes.append(ax)
    fig.subplots_adjust(left=0.0, right=0.94, top=0.93, bottom=0.01, wspace=0.0, hspace=0.12)
    _time_colorbar(fig, axes, norm)
    fig.suptitle(f"{view.name}: learned vector fields $v_\\theta(t, x)$ (rows: t = {', '.join(f'{t:g}' for t in times)}"
                 "; arrow scale per panel)", fontsize=14)
    return fig


def plot_learned_paths(view):
    """Each model's paths from ``x0`` (thick) and the test source cells over the kernel graph, with the reference paths."""
    _require_fitted(view)
    arrays, paths, colors = view.arrays, view.group("learned_paths"), view.colors
    norm = _time_norm(view)
    graph_lims = _reference_limits(view)
    learned = np.concatenate([p.reshape(-1, p.shape[-1]) for p in paths.values()])
    lo = np.minimum([low for low, _ in graph_lims], learned.min(axis=0))  # every node and path inside the box
    hi = np.maximum([high for _, high in graph_lims], learned.max(axis=0))
    lims = list(zip(lo, hi, strict=True))
    fig = plt.figure(figsize=(5.5 * len(paths), 5.8))
    axes = []
    for c, (m, model_paths) in enumerate(paths.items()):
        ax = fig.add_subplot(1, len(paths), c + 1, projection="3d", computed_zorder=False)
        _draw_graph(ax, view, norm)
        for i, p in enumerate(model_paths):
            ax.plot(*p.T, color=colors[m], lw=3 if i == 0 else 1.2, zorder=4)
            ax.scatter(*p[-1], marker="x", s=25, color="black", depthshade=False, zorder=4)
        ax.plot(*arrays["reference/rfm_paths"][0].T, color="black", lw=1.5, ls="--", zorder=4, label="reference RFM path")
        ax.plot(*arrays["reference/fm_paths"][0].T, color="black", lw=1.5, ls=":", zorder=4, label="straight path")
        _mark_pair(ax, view)
        _setup_axes(ax, lims, view.labels)
        ax.set_title(m, fontsize=11, color=colors[m])
        axes.append(ax)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.subplots_adjust(left=0.0, right=0.94, top=0.86, bottom=0.02, wspace=0.0)
    _time_colorbar(fig, axes, norm, label="experimental time (graph node)")
    fig.suptitle(f"{view.name}: learned trajectories over the {view.meta['kernel_name']} graph (thick: from $x_0$; "
                 "crosses: end points)", fontsize=13)
    return fig


def plot_predictions(view, split="val"):
    """Each model's predicted target cells of ``split`` against the observed target cells of ``split``."""
    _require_fitted(view)
    s, t = view.meta["source_time"], view.meta["target_time"]
    predictions, colors, endpoints = view.group(f"predicted/{split}"), view.colors, view.tables["endpoints"]
    target = view.cells(split, t)
    lims, _ = axis_limits(view.X)
    fig = plt.figure(figsize=(5.5 * len(predictions), 5.8))
    for c, (m, predicted) in enumerate(predictions.items()):
        ax = fig.add_subplot(1, len(predictions), c + 1, projection="3d")
        ax.scatter(*target.T, s=3, alpha=0.25, color="tab:orange", depthshade=False, label=f"{split} t={t:g} (observed)")
        ax.scatter(*predicted.T, s=3, alpha=0.4, color=colors[m], depthshade=False, label="prediction")
        _setup_axes(ax, lims, view.labels)
        e = endpoints.loc[(split, m)]
        ax.set_title(f"{m}\nenergy² {e.energy_distance_squared:.3f}, W2 {e.wasserstein_2:.3f}", fontsize=10,
                     color=colors[m])
        ax.legend(loc="upper left", fontsize=8, markerscale=3)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.84, bottom=0.02, wspace=0.0)
    name = SPLIT_NAMES.get(split, split)
    fig.suptitle(f"{view.name}: {name} t={s:g} cells pushed to t={t:g} vs. the observed {name} t={t:g} cells",
                 fontsize=13)
    return fig
