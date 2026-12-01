"""Loading a time course and its views (coordinates) according to a :class:`~cellflow.experiments.DataConfig`."""

import json
import logging
from dataclasses import dataclass

import numpy as np

from cellflow.data._views import cells_at, find_genes, gene_view, stratified_group_split, unique_points

__all__ = ["ScenarioData", "View", "load_scenario_data", "view_table"]

logger = logging.getLogger(__name__)


@dataclass
class View:
    """The coordinates of all cells in one view."""

    name: str
    X: np.ndarray
    labels: list[str]
    clip: bool
    unit: str


@dataclass
class ScenarioData:
    """Times, the split and the views of all cells."""

    time: np.ndarray
    split: np.ndarray
    views: dict[str, View]
    source_time: float
    target_time: float

    @property
    def time_levels(self):
        """The observed time points, sorted."""
        return np.unique(self.time)

    def cells(self, view, split_name, t):
        """Coordinates in ``view`` (a name or :class:`View`) of the cells in ``split_name`` observed at ``t``."""
        view = self.views[view] if isinstance(view, str) else view
        return cells_at(view.X, self.split, self.time, split_name, t)


def _scenario_entry(scenarios, path, view_name):
    if scenarios is None:
        raise ValueError(f"view {view_name!r} refers to scenario {path!r}, but data.scenarios is not set.")
    node = scenarios
    for part in path.split("/"):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"view {view_name!r}: scenario path {path!r} not found (at {part!r}).")
        node = node[part]
    return node


def _load_view(adata, config, layer, scenarios, pca):
    labels = config.labels
    if config.kind == "genes":
        if config.scenario is not None:
            entry = _scenario_entry(scenarios, config.scenario, config.name)
            genes, labels = list(entry["var_names"]), labels or list(entry.get("symbols", entry["var_names"]))
        else:
            genes = list(config.features)
            if not set(genes) <= set(adata.var_names):
                genes = find_genes(adata.var_names, genes)
            labels = labels or [str(f) for f in config.features]
        X = gene_view(adata, genes, layer=layer)
    elif config.kind == "pca":
        if pca is None:
            raise ValueError(f"view {config.name!r} needs data.pca.")
        if config.scenario is not None:
            entry = _scenario_entry(scenarios, config.scenario, config.name)
            columns = [int(c) for c in entry["pcs"]]
            labels = labels or list(entry.get("labels", [f"PC{c + 1}" for c in columns]))
        else:
            columns = [int(c) for c in config.features]
            labels = labels or [f"PC{c + 1}" for c in columns]
        X = np.ascontiguousarray(pca["scores"][:, columns], dtype=np.float32)
    else:
        columns = [int(c) for c in config.features]
        X = np.ascontiguousarray(np.asarray(adata.obsm[config.key])[:, columns], dtype=np.float32)
        labels = labels or [f"{config.key}[{c}]" for c in columns]
    if X.ndim != 2 or len(labels) != X.shape[1] or not np.all(np.isfinite(X)):
        raise ValueError(f"view {config.name!r}: invalid coordinates of shape {X.shape} for labels {labels}.")
    return View(config.name, X, labels, bool(config.clip), config.unit)


def load_scenario_data(config):
    """Read the AnnData, preprocess it, split the cells and extract every view.

    Parameters
    ----------
    config
        A :class:`~cellflow.experiments.DataConfig`.

    Returns
    -------
    :class:`ScenarioData`.
    """
    import anndata as ad
    import scanpy as sc

    logger.info("Reading %s", config.adata)
    adata = ad.read_h5ad(config.adata)
    if config.normalize_total is not None:
        sc.pp.normalize_total(adata, target_sum=config.normalize_total)
    if config.log1p:
        sc.pp.log1p(adata)
    scenarios = None
    if config.scenarios is not None:
        with open(config.scenarios) as handle:
            scenarios = json.load(handle)
    pca = None
    if config.pca is not None:
        pca = dict(np.load(config.pca, allow_pickle=False))
        if "obs_names" in pca and not np.array_equal(pca["obs_names"], adata.obs_names.to_numpy(dtype=str)):
            raise ValueError(f"{config.pca}: obs_names do not match {config.adata}.")

    time = adata.obs[config.time_key].to_numpy(np.float64)
    for t in (config.source_time, config.target_time):
        if not np.isclose(time, t).any():
            raise ValueError(f"No cells at time {t} in obs[{config.time_key!r}].")
    groups = (adata.obs[config.group_key].astype(str).to_numpy() if config.group_key is not None
              else adata.obs_names.to_numpy(dtype=str))
    split = stratified_group_split(time, groups, config.split.fractions, config.split.seed)
    views = {v.name: _load_view(adata, v, config.layer, scenarios, pca) for v in config.views}
    return ScenarioData(time, split, views, float(config.source_time), float(config.target_time))


def view_table(data):
    """Coordinates, zero fraction and range per coordinate, and the number of distinct points of every view."""
    import pandas as pd

    rows = {}
    for name, view in data.views.items():
        X = view.X
        rows[name] = {
            "coordinates": ", ".join(view.labels),
            "zero fraction per coordinate": ", ".join(f"{v:.2f}" for v in (X == 0).mean(0)),
            "range per coordinate": ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in zip(X.min(0), X.max(0), strict=True)),
            "distinct points": len(unique_points(X)[1]),
        }
    return pd.DataFrame(rows).T
