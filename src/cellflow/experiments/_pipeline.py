"""The scenario comparison: geometry, reference fields, training and evaluation of all variants in every view."""

import dataclasses
import datetime
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cellflow.data._views import split_table
from cellflow.experiments._config import config_to_dict
from cellflow.experiments._data import load_scenario_data, view_table
from cellflow.experiments._evaluation import (
    endpoint_metrics,
    intermediate_metrics,
    learned_fields,
    learned_paths,
    summary_rows,
)
from cellflow.experiments._geometry import (
    ViewGeometry,
    fit_view_geometry,
    geometry_row,
    graph_construction_ids,
    graph_overview,
    graph_points,
    mean_pair_distance,
    reference_fields,
    resolve_kernel,
    velocity_cap,
)
from cellflow.experiments._results import ScenarioResults, ViewResults, slugify
from cellflow.experiments._variants import TARGET_KEY, build_variant, save_params, train_variants
from cellflow.model._transport import SOURCE_KEY, count_parameters, make_transport_adata
from cellflow.ode_solver._paths import predict_from
from cellflow.preprocessing._graph_diagnostics import sigma_sweep
from cellflow.preprocessing._support import CellCloud

__all__ = ["run_scenario_comparison"]

logger = logging.getLogger(__name__)

DEFAULT_COLORS = ("tab:green", "tab:cyan", "tab:purple", "tab:pink", "tab:blue", "tab:orange", "tab:brown",
                  "tab:olive", "tab:gray", "tab:red")
CONDITION_NAME = "target cells"


def _git_commit():
    try:
        root = Path(__file__).resolve().parents[3]
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return None


def _run_meta(config, colors):
    import jax

    variants = config.variants
    rfm = [v for v in variants if v.flow == "rfm"]
    fm = [v for v in variants if v.flow == "fm"]
    baseline = next(v for v in variants if v.name == config.baseline)
    reference_colors = {
        "rfm": colors[next((v for v in rfm if v.coupling == "biharmonic"), rfm[0]).name] if rfm else "tab:green",
        "fm": colors[(baseline if baseline.flow == "fm" else fm[0]).name] if fm else "tab:pink",
    }
    return {
        "name": config.name,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
        "git_commit": _git_commit(),
        "kernel_profile": config.graph.kernel.profile,
        "kernel_name": config.graph.kernel.display_name,
        "models": [v.name for v in variants],
        "colors": colors,
        "reference_colors": reference_colors,
        "baseline": config.baseline,
        "baseline_label": config.baseline_label,
        "source_time": config.data.source_time,
        "target_time": config.data.target_time,
    }


def _check_output(directory, overwrite):
    if (directory / "run.json").exists() and not overwrite:
        raise FileExistsError(f"{directory} already holds results; set output.overwrite (or --overwrite) to replace them.")


def run_scenario_comparison(config, save=True, provenance=None):
    """Run the whole comparison of :class:`~cellflow.experiments.ScenarioConfig` and (optionally) save it.

    Steps, per view:

    1. the graph points (training cells only), the kernel parameters set to ``auto`` (chosen for
       these points, see :func:`~cellflow.preprocessing.select_cknn_parameters`) and the kernel graph, for drawing;
    2. the kernel fit; a view whose graph is disconnected is dropped (with a bandwidth sweep for ``fixed_gaussian``);
    3. the reference fields of RFM and FM towards one target point, and their integral curves;
    4. one model per variant, trained from the source to the target training cells;
    5. the learned fields and paths, the predicted target cells (validation and test) and the
       integrated validation cells at the intermediate days, all against held-out cells.

    Parameters
    ----------
    config
        The configuration.
    save
        Write the results (and, with ``output.save_params``, the trained parameters) to ``config.output.dir``.
    provenance
        Extra entries for the run metadata, e.g. the command line and the configuration file.

    Returns
    -------
    :class:`~cellflow.experiments.ScenarioResults`.
    """
    started = time.perf_counter()
    out_dir = Path(config.output.dir)
    if save:
        _check_output(out_dir, config.output.overwrite)
    colors = {v.name: v.color or DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i, v in enumerate(config.variants)}
    meta = {**_run_meta(config, colors), **(provenance or {})}
    logger.info("Run %s on %s", config.name, meta["devices"])

    data = load_scenario_data(config.data)
    s, t = data.source_time, data.target_time
    time_levels = data.time_levels
    meta["time_levels"] = time_levels.tolist()
    tables = {"split": split_table(data.split, data.time), "views": view_table(data)}
    kernel, evaluation = config.graph.kernel, config.evaluation
    graph_ids = graph_construction_ids(data.split, config.graph.max_cells, config.graph.seed)
    model_names = [v.name for v in config.variants]

    views, graph_rows, geometry_rows, reference_rows, path_rows, summary = {}, {}, {}, {}, {}, {}
    for name, view in data.views.items():
        logger.info("===== %s =====", name)
        result = ViewResults(name, {
            "labels": view.labels, "unit": view.unit, "clip": view.clip, "fitted": False, "drop_reason": None,
            "kernel_profile": kernel.profile, "kernel_name": kernel.display_name, "models": model_names,
            "colors": colors, "reference_colors": meta["reference_colors"], "baseline": config.baseline,
            "source_time": s, "target_time": t,
        }, {"X": view.X}, time=data.time, split=data.split)
        views[name] = result

        # graph and geometry
        points, point_time = graph_points(view.X, data.time, graph_ids)
        try:
            view_kernel, selection = resolve_kernel(kernel, points)
        except ValueError as error:  # sigma: auto with a fixed delta that disconnects the graph
            if config.graph.on_disconnected == "error":
                raise
            logger.warning("%s: no kernel selection (%s)", name, error)
            view_kernel, selection = dataclasses.replace(kernel, sigma=None), None
        if selection is not None:
            result.tables["kernel_selection"] = selection.candidates
            result.meta["kernel_selection"] = selection.summary()
        arrays, graph_rows[name], graph_meta = graph_overview(points, point_time, view_kernel)
        result.arrays.update(arrays)
        result.meta.update(graph_meta)
        try:
            fit = fit_view_geometry(points, view_kernel)
        except ValueError as error:  # disconnected graph
            if config.graph.on_disconnected == "error":
                raise
            logger.warning("%s: not fitted (%s)", name, error)
            result.meta["drop_reason"] = str(error)
            if view_kernel.profile == "fixed_gaussian" and config.graph.sigma_sweep:
                result.tables["sigma_sweep"] = sigma_sweep(points, config.graph.sigma_sweep,
                                                           density_k=view_kernel.density_k, delta=view_kernel.delta)
            continue
        logger.info("%s: kernel fitted in %.2fs", name, fit.diagnostics["fit_seconds"])
        source, target = data.cells(view, "train", s), data.cells(view, "train", t)
        mean_distance = mean_pair_distance(source, target, evaluation.velocity_cap_pairs, evaluation.velocity_cap_seed)
        geometry = ViewGeometry(points, point_time, fit, CellCloud(points, fit.kernel),
                                CellCloud.project if view.clip else None, mean_distance,
                                velocity_cap(config.rfm, mean_distance))
        geometry_rows[name] = geometry_row(geometry, view.X, data.split, view_kernel, len(source), len(target), s, t)
        result.meta.update(fitted=True, velocity_cap=geometry.velocity_cap, mean_distance=float(mean_distance))

        # reference fields towards one target point
        arrays, reference_rows[name] = reference_fields(geometry, time_levels, s, t, evaluation, view.clip)
        result.arrays.update(arrays)

        # training
        train_adata = make_transport_adata(source, target, TARGET_KEY)
        models = {v.name: build_variant(v, config, train_adata, geometry) for v in config.variants}
        logger.info("source %s, target %s; velocity-field parameters: %s", source.shape, target.shape,
                    f"{count_parameters(next(iter(models.values()))):,}")
        losses, seconds, result.tables["training"] = train_variants(models, config.training)
        result.add_group("losses", losses)
        if evaluation.check_public_predict:  # predictions from arbitrary starts agree with the public predict API
            first = next(iter(models.values()))
            public = first.predict(
                train_adata[train_adata.obs[SOURCE_KEY]].copy(),
                covariate_data=pd.DataFrame({SOURCE_KEY: [True], TARGET_KEY: [True], "condition": [CONDITION_NAME]}),
                condition_id_key="condition", max_steps=evaluation.max_ode_steps,
            )
            np.testing.assert_allclose(predict_from(first, source, evaluation.max_ode_steps),
                                       np.asarray(public[CONDITION_NAME]), rtol=1e-4, atol=1e-4)
        if save and config.output.save_params:
            for m, model in models.items():
                save_params(model, out_dir / "params" / slugify(name) / f"{slugify(m)}.msgpack")

        # evaluation
        logger.info("%s: learned fields and paths", name)
        x0, x1 = result.arrays["reference/x0"], result.arrays["reference/x1"]
        fields, result.tables["learned_fields"] = learned_fields(
            models, result.arrays["reference/field_points"], evaluation.field_times, config.baseline,
            config.baseline_label)
        result.add_group("learned_field", fields)
        result.meta["field_times"] = list(evaluation.field_times)
        paths, result.arrays["path_times"], rows = learned_paths(
            models, x0, x1, data.cells(view, "test", s), geometry.cloud, evaluation)
        result.add_group("learned_paths", paths)
        path_rows.update({(name, m): row for m, row in rows.items()})

        logger.info("%s: endpoint and intermediate metrics", name)
        drop = [] if view.clip else ["negative_expression_fraction"]  # sign is meaningless for signed coordinates
        predictions, result.tables["endpoints"] = endpoint_metrics(models, view, data, geometry.cloud, evaluation, drop)
        for split_name, values in predictions.items():
            result.add_group(f"predicted/{split_name}", values)
        val_steps, result.tables["intermediate"] = intermediate_metrics(models, view, data, geometry.cloud,
                                                                         evaluation, drop)
        result.add_group("val_steps", val_steps)
        summary.update(summary_rows(name, models, result.tables["endpoints"], result.tables["intermediate"], rows,
                                    val_steps, seconds, t))
        result.meta["n_parameters"] = count_parameters(next(iter(models.values())))

    tables["geometry"] = pd.DataFrame(geometry_rows)
    tables["graphs"] = pd.DataFrame(graph_rows)
    tables["reference"] = pd.DataFrame(reference_rows)
    if path_rows:
        tables["paths"] = pd.DataFrame(path_rows).T.rename_axis(["view", "model"])
        tables["summary"] = pd.DataFrame.from_dict(summary, orient="index").rename_axis(["view", "model"])
    meta.update(
        fitted_views=[n for n, v in views.items() if v.fitted],
        dropped_views={n: v.meta["drop_reason"] for n, v in views.items() if not v.fitted},
        finished=datetime.datetime.now().isoformat(timespec="seconds"),
        runtime_seconds=time.perf_counter() - started,
    )
    results = ScenarioResults(config_to_dict(config), meta, data.time, data.split, tables, views)
    if save:
        results.save(out_dir)
        logger.info("Results written to %s (%.0fs)", out_dir, meta["runtime_seconds"])
    return results
