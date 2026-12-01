"""Results of a scenario comparison, and their files.

Layout of a results directory::

    config.yaml                  the configuration that produced the results (paths resolved)
    run.json                     run metadata: views, models, colors, devices, timings
    arrays.npz                   time and split label of every cell
    tables/<name>.pkl, .csv      run-level tables (split, views, geometry, graphs, reference, paths, summary)
    views/<view>/view.json       view metadata (labels, kernel, velocity cap, models, ...)
    views/<view>/arrays.npz      coordinates, graph, reference fields and paths, losses, learned fields and paths, predictions
    views/<view>/tables/...      view-level tables (kernel_selection, sigma_sweep, training, learned_fields, endpoints,
                                 intermediate)
    params/<view>/<model>.msgpack  trained velocity-field parameters (``flax.serialization``), if saved

The ``.pkl`` tables are read back; the ``.csv`` copies are for a quick look.
"""

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cellflow.data._views import cells_at

__all__ = ["ScenarioResults", "ViewResults", "load_results", "merge_results", "slugify"]


def slugify(name):
    """File-system name: ``"RFM + biharmonic OT"`` → ``"rfm_biharmonic_ot"``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _write_json(path, data):
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, default=_json_default)


def _read_json(path):
    with open(path) as handle:
        return json.load(handle)


def _write_tables(directory, tables):
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_pickle(directory / f"{name}.pkl")
        table.to_csv(directory / f"{name}.csv")


def _read_tables(directory, names):
    return {name: pd.read_pickle(directory / f"{name}.pkl") for name in names}


def _read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@dataclass
class ViewResults:
    """Everything computed for one view.

    Attributes
    ----------
    name
        View name.
    meta
        Labels, unit, kernel, velocity cap, model names and colors, and why the view was dropped (if it was).
    arrays
        Named arrays; per-model arrays are keyed ``"<group>/<model>"`` (see :meth:`group`).
    tables
        View-level tables.
    time, split
        Time and split label of every cell (shared by all views).
    """

    name: str
    meta: dict
    arrays: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    time: np.ndarray | None = None
    split: np.ndarray | None = None

    @property
    def X(self):
        """Coordinates of all cells."""
        return self.arrays["X"]

    @property
    def labels(self):
        return self.meta["labels"]

    @property
    def unit(self):
        return self.meta["unit"]

    @property
    def clip(self):
        return self.meta["clip"]

    @property
    def fitted(self):
        """Whether the kernel geometry was fitted, i.e. the view takes part in the comparison."""
        return self.meta["fitted"]

    @property
    def models(self):
        return list(self.meta.get("models", []))

    @property
    def colors(self):
        return dict(self.meta.get("colors", {}))

    @property
    def time_levels(self):
        return np.unique(self.time)

    def cells(self, split_name, t):
        """Coordinates of the cells in ``split_name`` observed at time ``t``."""
        return cells_at(self.X, self.split, self.time, split_name, t)

    def group(self, prefix):
        """Arrays keyed ``"<prefix>/<name>"`` as ``{name: array}``, models in the configured order."""
        start = prefix.rstrip("/") + "/"
        found = {key[len(start):]: value for key, value in self.arrays.items()
                 if key.startswith(start) and "/" not in key[len(start):]}
        order = [m for m in self.models if m in found] + [k for k in found if k not in self.models]
        return {key: found[key] for key in order}

    def add_group(self, prefix, values):
        """Store ``{name: array}`` under ``"<prefix>/<name>"``."""
        for key, value in values.items():
            self.arrays[f"{prefix}/{key}"] = np.asarray(value)


@dataclass
class ScenarioResults:
    """Results of :func:`~cellflow.experiments.run_scenario_comparison` for all views."""

    config: dict
    meta: dict
    time: np.ndarray
    split: np.ndarray
    tables: dict = field(default_factory=dict)
    views: dict = field(default_factory=dict)

    @property
    def fitted_views(self):
        """Views that take part in the comparison."""
        return [v for v in self.views.values() if v.fitted]

    @property
    def dropped_views(self):
        """Views whose geometry could not be fitted (e.g. a disconnected graph)."""
        return [v for v in self.views.values() if not v.fitted]

    @property
    def colors(self):
        return dict(self.meta.get("colors", {}))

    def describe(self):
        """Where the results come from: command, run time, devices, commit, views and models."""
        m = self.meta
        minutes = f", {m['runtime_seconds'] / 60:.1f} min" if "runtime_seconds" in m else ""
        lines = [
            f"{m['name']}: {m.get('command', '(no command recorded)')}",
            f"run {m.get('created')} to {m.get('finished')}{minutes} on {', '.join(m.get('devices', []))}, "
            f"commit {m.get('git_commit')}",
            f"kernel: {m.get('kernel_name')}; models: {', '.join(m.get('models', []))}",
            f"views fitted: {', '.join(v.name for v in self.fitted_views) or 'none'}; "
            f"dropped: {', '.join(v.name for v in self.dropped_views) or 'none'}",
        ]
        return "\n".join(lines)

    def save(self, directory):
        """Write the results to ``directory`` (see the module docstring); replaces earlier tables and views."""
        import yaml

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for stale in ("tables", "views"):
            if (directory / stale).is_dir():
                shutil.rmtree(directory / stale)
        with open(directory / "config.yaml", "w") as handle:
            yaml.safe_dump(self.config, handle, sort_keys=False)
        meta = {**self.meta, "tables": list(self.tables), "views": list(self.views),
                "view_dirs": {name: slugify(name) for name in self.views}}
        _write_json(directory / "run.json", meta)
        np.savez_compressed(directory / "arrays.npz", time=np.asarray(self.time), split=np.asarray(self.split, dtype=str))
        _write_tables(directory / "tables", self.tables)
        for name, view in self.views.items():
            view_dir = directory / "views" / slugify(name)
            view_dir.mkdir(parents=True, exist_ok=True)
            _write_json(view_dir / "view.json", {**view.meta, "tables": list(view.tables)})
            np.savez_compressed(view_dir / "arrays.npz", **view.arrays)
            _write_tables(view_dir / "tables", view.tables)
        return directory

    @classmethod
    def load(cls, directory):
        """Read results written by :meth:`save`."""
        import yaml

        directory = Path(directory)
        if not (directory / "run.json").is_file():
            raise FileNotFoundError(f"No results in {directory} (run.json is missing).")
        meta = _read_json(directory / "run.json")
        with open(directory / "config.yaml") as handle:
            config = yaml.safe_load(handle)
        arrays = _read_npz(directory / "arrays.npz")
        time, split = arrays["time"], arrays["split"]
        tables = _read_tables(directory / "tables", meta["tables"])
        views = {}
        for name in meta["views"]:
            view_dir = directory / "views" / meta["view_dirs"][name]
            view_meta = _read_json(view_dir / "view.json")
            views[name] = ViewResults(name, view_meta, _read_npz(view_dir / "arrays.npz"),
                                      _read_tables(view_dir / "tables", view_meta["tables"]), time, split)
        return cls(config, meta, time, split, tables, views)


def load_results(directory):
    """Read a results directory written by the scenario comparison, see :class:`ScenarioResults`."""
    return ScenarioResults.load(directory)


def _merge_table(name, frames, view_names):
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    if any(set(f.columns) & view_names for f in frames):  # one column per view: geometry, graphs, reference
        return pd.concat(frames, axis=1)
    if any("view" in f.index.names or set(f.index) & view_names for f in frames):  # rows per view: views, paths, summary
        return pd.concat(frames, axis=0)
    for f in frames[1:]:  # shared by all parts, e.g. the split
        if not f.equals(frames[0]):
            raise ValueError(f"Table {name!r} differs between the parts.")
    return frames[0]


def merge_results(parts):
    """One :class:`ScenarioResults` from runs of the same configuration on disjoint views.

    For example the results of one job per view (``run_scenario_comparison.py ... --views``), so that
    long trainings run in parallel. The parts must share the cells, the split and the run name. Run-level
    tables are joined (one column per view, or rows per view); ``runtime_seconds`` is that of the
    slowest part and ``merged_from`` lists each part's command, devices and run time. Trained
    parameters are not part of the results: copy each part's ``params/<view>`` directory.
    """
    parts = list(parts)
    if not parts:
        raise ValueError("Nothing to merge.")
    first = parts[0]
    names = [name for part in parts for name in part.views]
    if len(set(names)) != len(names):
        raise ValueError(f"The parts share views: {names}.")
    for part in parts[1:]:
        if part.meta.get("name") != first.meta.get("name"):
            raise ValueError(f"Different runs: {part.meta.get('name')!r} and {first.meta.get('name')!r}.")
        if not (np.array_equal(part.time, first.time) and np.array_equal(part.split, first.split)):
            raise ValueError("The parts differ in their cells or split.")

    config = dict(first.config)
    config["data"] = {**first.config["data"], "views": [v for part in parts for v in part.config["data"]["views"]]}
    meta = {
        **first.meta,
        "command": " ; ".join(str(part.meta.get("command")) for part in parts),
        "devices": sorted({d for part in parts for d in part.meta.get("devices", [])}),
        "created": min(part.meta["created"] for part in parts),
        "finished": max(part.meta["finished"] for part in parts),
        "runtime_seconds": max(part.meta["runtime_seconds"] for part in parts),
        "fitted_views": [n for part in parts for n in part.meta.get("fitted_views", [])],
        "dropped_views": {k: v for part in parts for k, v in part.meta.get("dropped_views", {}).items()},
        "merged_from": [{key: part.meta.get(key) for key in ("command", "devices", "created", "finished",
                                                              "runtime_seconds", "git_commit")} for part in parts],
    }
    view_names = set(names)
    table_names = list(dict.fromkeys(t for part in parts for t in part.tables))
    tables = {t: _merge_table(t, [part.tables[t] for part in parts if t in part.tables], view_names) for t in table_names}
    views = {name: view for part in parts for name, view in part.views.items()}
    return ScenarioResults(config, meta, first.time, first.split, tables, views)
