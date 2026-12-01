"""Low-dimensional coordinates ("views") of a single-cell time course, and a group-aware split by time point."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

__all__ = ["SPLITS", "cells_at", "find_genes", "gene_view", "split_table", "stratified_group_split", "unique_points"]

SPLITS = ("train", "val", "test")


def find_genes(var_names, symbols):
    """``var_names`` entries whose gene symbol (text before a space or ``(``) matches each symbol."""
    base = pd.Series(np.asarray(var_names), index=var_names).str.split(r"[\s(]", n=1, regex=True).str[0].str.upper()
    found = []
    for symbol in symbols:
        matches = base.index[base == symbol.upper()]
        if len(matches) != 1:
            raise KeyError(f"{symbol}: {len(matches)} matching genes.")
        found.append(matches[0])
    return found


def gene_view(adata, genes, layer=None):
    """Dense ``float32`` expression matrix of ``genes``, shape ``(n_cells, len(genes))``."""
    matrix = adata[:, genes].X if layer is None else adata[:, genes].layers[layer]
    matrix = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    return matrix.astype(np.float32)


def stratified_group_split(strata, groups, fractions, seed):
    """Assign every cell to ``train``/``val``/``test``, per stratum, keeping each group in one split.

    ``fractions`` maps split name to its share. Within each stratum (time point) the groups are
    shuffled and filled into the splits in order until each split has its share of cells, so the
    shares hold per time point up to the size of one group.
    """
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Split fractions must sum to one.")
    strata, groups = np.asarray(strata), np.asarray(groups)
    rng = np.random.default_rng(seed)
    labels = np.empty(len(strata), dtype=object)
    names = list(fractions)
    for stratum in np.unique(strata):
        in_stratum = np.flatnonzero(strata == stratum)
        group_ids, group_sizes = np.unique(groups[in_stratum], return_counts=True)
        order = rng.permutation(len(group_ids))
        bounds = np.cumsum([fractions[name] for name in names]) * len(in_stratum)
        filled = np.cumsum(group_sizes[order]) - group_sizes[order] / 2  # group midpoints
        split_of_group = dict(zip(group_ids[order], np.array(names)[np.searchsorted(bounds, filled)], strict=True))
        labels[in_stratum] = [split_of_group[g] for g in groups[in_stratum]]
    return labels


def split_table(split, time):
    """Cells per split and time point, with row and column totals."""
    return pd.crosstab(pd.Series(split, name="split"), pd.Series(time, name="time"), margins=True).reindex(
        [*SPLITS, "All"]
    )


def unique_points(points, decimals=5):
    """Distinct rows of ``points`` (after rounding), their multiplicities and the inverse index."""
    rounded = np.round(np.asarray(points, dtype=np.float64), decimals)
    unique, inverse, counts = np.unique(rounded, axis=0, return_inverse=True, return_counts=True)
    return unique.astype(np.float32), counts, inverse.ravel()


def cells_at(points, split, time, split_name, t):
    """Rows of ``points`` in split ``split_name`` observed at time ``t``."""
    return np.asarray(points)[(np.asarray(split) == split_name) & np.isclose(time, t)]
