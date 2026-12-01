"""Evaluating trained variants: learned fields and paths, endpoints at the target time, intermediate days, summary."""

import logging

import numpy as np
import pandas as pd

from cellflow.data._views import unique_points
from cellflow.metrics._distributions import metric_table, path_metrics
from cellflow.ode_solver._paths import evaluate_learned_field, integrate_learned_paths, predict_from

__all__ = [
    "endpoint_metrics",
    "intermediate_metrics",
    "learned_fields",
    "learned_paths",
    "model_time",
    "summary_rows",
]

logger = logging.getLogger(__name__)


def model_time(t, source_time, target_time):
    """Model time in ``[0, 1]`` of the observed time ``t`` (linear between source and target time)."""
    return (t - source_time) / (target_time - source_time)


def learned_fields(models, field_points, field_times, baseline, baseline_label):
    """``v_θ(t, x)`` of every model on ``field_points`` at ``field_times``, and its speed and agreement with ``baseline``.

    Returns
    -------
    ``(fields, table)``: ``{model: array (n_times, n_points, d)}`` and, per model and time, the
    median speed and the median cosine similarity with the baseline model's field.
    """
    fields = {m: np.stack([evaluate_learned_field(model, field_points, t) for t in field_times])
              for m, model in models.items()}
    rows = {}
    for m, values in fields.items():
        for k, t in enumerate(field_times):
            v, ref = values[k], fields[baseline][k]
            cos = np.sum(v * ref, axis=1) / np.maximum(np.linalg.norm(v, axis=1) * np.linalg.norm(ref, axis=1), 1e-12)
            rows[(m, t)] = {"median speed": float(np.median(np.linalg.norm(v, axis=1))),
                            f"median cosine with {baseline_label} field": float(np.median(cos))}
    return fields, pd.DataFrame(rows).T.unstack(1)


def learned_paths(models, x0, x1, test_sources, cloud, evaluation):
    """Paths of every model from ``x0`` and from distinct test source cells, with path diagnostics.

    Returns
    -------
    ``(paths, save_times, rows)``: ``{model: (n_starts, n_times, d)}``, the saved times, and one
    row of :func:`~cellflow.metrics.path_metrics` per model plus the end distance of the ``x0``
    path to ``x1`` and the largest number of adaptive steps.
    """
    candidates = unique_points(test_sources)[0]
    n_starts = min(evaluation.path_starts, len(candidates))
    chosen = np.random.default_rng(evaluation.path_start_seed).choice(len(candidates), n_starts, replace=False)
    starts = np.vstack([x0[None, :], candidates[chosen]])
    save_times = np.linspace(0.0, 1.0, evaluation.path_save_times, dtype=np.float32)
    paths, rows = {}, {}
    for m, model in models.items():
        paths[m], steps = integrate_learned_paths(model, starts, save_times, rtol=evaluation.rtol, atol=evaluation.atol,
                                                  max_steps=evaluation.max_ode_steps)
        rows[m] = {**path_metrics(cloud, paths[m]),
                   "x0 path: end distance to x1": float(np.linalg.norm(paths[m][0, -1] - x1)),
                   "adaptive steps (max)": int(steps.max())}
    return paths, save_times, rows


def endpoint_metrics(models, view, data, cloud, evaluation, drop_columns):
    """Source cells of the validation and test split pushed to the target time, against the observed target cells.

    The unchanged source and the training target cells (the finite-sample floor) are added as references.

    Returns
    -------
    ``(predictions, table)``: ``{split: {model: predicted cells}}`` and the metrics indexed by ``(split, cloud)``.
    """
    s, t = data.source_time, data.target_time
    floor = data.cells(view, "train", t)
    predictions, tables = {}, {}
    for split_name in ("val", "test"):
        source, target = data.cells(view, split_name, s), data.cells(view, split_name, t)
        predictions[split_name] = {m: predict_from(model, source, evaluation.max_ode_steps) for m, model in models.items()}
        clouds = {"unchanged source": source, f"training t={t:g} cells (floor)": floor, **predictions[split_name]}
        tables[split_name] = metric_table(clouds, target, cloud, wasserstein_max_points=evaluation.wasserstein_max_points)
    table = pd.concat(tables, names=["split", "cloud"]).drop(columns=drop_columns)
    return predictions, table


def intermediate_metrics(models, view, data, cloud, evaluation, drop_columns):
    """Validation source cells integrated to the intermediate days, against the validation cells of those days.

    Model time is mapped linearly to observed time (see :func:`model_time`); the training cells of
    each day give the floor.

    Returns
    -------
    ``(steps, table)``: adaptive solver steps per validation cell and model, and the metrics indexed
    by ``(time, cloud)``.
    """
    s, t1 = data.source_time, data.target_time
    days = evaluation.intermediate_times
    if days is None:
        days = [t for t in data.time_levels if min(s, t1) < t < max(s, t1)]
    days = [float(t) for t in days]
    source = data.cells(view, "val", s)
    save_times = np.array([0.0, *[model_time(t, s, t1) for t in days], 1.0], dtype=np.float32)
    states, steps = {}, {}
    for m, model in models.items():
        states[m], steps[m] = integrate_learned_paths(model, source, save_times, rtol=evaluation.rtol,
                                                      atol=evaluation.atol, max_steps=evaluation.max_ode_steps)
    rows = []
    for k, t in enumerate(days, start=1):
        clouds = {"unchanged source": source, "training cells of the day (floor)": data.cells(view, "train", t),
                  **{m: states[m][:, k] for m in states}}
        table = metric_table(clouds, data.cells(view, "val", t), cloud,
                             wasserstein_max_points=evaluation.wasserstein_max_points)
        rows.append(table.assign(time=t).rename_axis("cloud").reset_index())
    if not rows:
        return steps, pd.DataFrame()
    return steps, pd.concat(rows).set_index(["time", "cloud"]).drop(columns=drop_columns)


def summary_rows(view_name, models, endpoints, intermediate, paths, val_steps, training_seconds, target_time):
    """One summary row per model and reference cloud of a view, keyed ``(view, model)``."""
    rows = {}
    for m in models:
        inter = intermediate.xs(m, level="cloud") if len(intermediate) else pd.DataFrame()
        rows[(view_name, m)] = {
            "val energy²": endpoints.loc[("val", m), "energy_distance_squared"],
            "test energy²": endpoints.loc[("test", m), "energy_distance_squared"],
            "val W2": endpoints.loc[("val", m), "wasserstein_2"],
            "test W2": endpoints.loc[("test", m), "wasserstein_2"],
            "val mean error": endpoints.loc[("val", m), "mean_error_to_target"],
            "intermediate energy² (mean)": inter["energy_distance_squared"].mean() if len(inter) else np.nan,
            "intermediate W2 (mean)": inter["wasserstein_2"].mean() if len(inter) else np.nan,
            "val predictions unsupported": endpoints.loc[("val", m), "unsupported_fraction"],
            "path length": paths[m]["mean_path_length"],
            "adaptive steps per val cell (median)": float(np.median(val_steps[m])),
            "adaptive steps per val cell (max)": int(val_steps[m].max()),
            "training s": training_seconds[m],
        }
    for ref in ("unchanged source", f"training t={target_time:g} cells (floor)"):
        rows[(view_name, ref)] = {"val energy²": endpoints.loc[("val", ref), "energy_distance_squared"],
                                  "test energy²": endpoints.loc[("test", ref), "energy_distance_squared"],
                                  "val W2": endpoints.loc[("val", ref), "wasserstein_2"],
                                  "test W2": endpoints.loc[("test", ref), "wasserstein_2"]}
    return rows
