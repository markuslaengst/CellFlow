"""``CellFlow`` for a single transport task: one source cloud (control) to one target cloud."""

import anndata as ad
import jax
import numpy as np
import pandas as pd

from cellflow.model._cellflow import CellFlow

__all__ = ["SOURCE_KEY", "count_parameters", "make_transport_adata", "prepare_transport_model"]

SOURCE_KEY = "control"
"""``obs`` column that flags the source (control) cells."""


def make_transport_adata(source, target, target_key):
    """AnnData with the source cloud as control and the target cloud flagged by ``target_key``."""
    n_source, n_target = len(source), len(target)
    return ad.AnnData(
        X=np.vstack((source, target)),
        obs=pd.DataFrame(
            {
                SOURCE_KEY: np.r_[np.ones(n_source, dtype=bool), np.zeros(n_target, dtype=bool)],
                target_key: np.r_[np.zeros(n_source, dtype=bool), np.ones(n_target, dtype=bool)],
            },
            index=[f"toy_{i}" for i in range(n_source + n_target)],
        ),
    )


def prepare_transport_model(adata, solver, target_key, **prepare_model_kwargs):
    """``CellFlow`` on ``adata`` with data prepared for the single transport condition, then ``prepare_model``.

    Parameters
    ----------
    adata
        AnnData from :func:`make_transport_adata`.
    solver
        Solver name, e.g. ``"otfm"`` (Euclidean flow matching) or ``"otrfm"`` (Riemannian flow matching).
    target_key
        ``obs`` column that flags the target cells; it is the only perturbation covariate.
    prepare_model_kwargs
        Keyword arguments for :meth:`cellflow.model.CellFlow.prepare_model`.
    """
    model = CellFlow(adata, solver=solver)
    model.prepare_data(sample_rep="X", control_key=SOURCE_KEY, perturbation_covariates={"transport": [target_key]})
    model.prepare_model(**prepare_model_kwargs)
    return model


def count_parameters(model):
    """Number of trainable velocity-field parameters."""
    return int(sum(p.size for p in jax.tree_util.tree_leaves(model.solver.vf_state.params)))
