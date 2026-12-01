import numpy as np
import pytest

from cellflow.experiments import KernelConfig, KernelSelectionConfig, apply_overrides, config_from_dict
from cellflow.experiments._geometry import fit_view_geometry, resolve_kernel


def minimal_config(kernel):
    return {
        "name": "test",
        "data": {"adata": "cells.h5ad", "views": [{"name": "view", "kind": "genes", "features": ["a", "b"]}]},
        "variants": [{"name": "FM", "flow": "fm", "coupling": "euclidean"}],
        "graph": {"kernel": kernel},
    }


def test_auto_parameters_are_read_from_the_configuration():
    data = apply_overrides(minimal_config({"profile": "gaussian"}), ["graph.kernel.delta=auto"])
    data["graph"]["kernel"].update(density_k="auto", sigma="auto", selection={"n_subsamples": 3, "margin": 1.1})
    kernel = config_from_dict(data).graph.kernel
    assert (kernel.density_k, kernel.delta, kernel.sigma) == ("auto", "auto", "auto")
    assert kernel.is_auto
    assert kernel.selection.n_subsamples == 3 and kernel.selection.margin == 1.1
    assert not KernelConfig().is_auto


def test_invalid_auto_settings():
    with pytest.raises(ValueError, match="needs delta: auto"):
        KernelConfig(density_k="auto", delta=2.0)
    with pytest.raises(ValueError, match="number or 'auto'"):
        KernelConfig(sigma="median")


@pytest.mark.parametrize("profile", ["fixed_gaussian", "gaussian"])
def test_resolved_kernel_fits_a_connected_geometry(profile):
    rng = np.random.default_rng(0)
    angle = rng.uniform(0.0, 2.0 * np.pi, 250)
    points = np.c_[np.cos(angle), np.sin(angle), 0.1 * rng.standard_normal(250)]
    kernel = KernelConfig(profile=profile, density_k="auto", delta="auto", sigma="auto", n_modes=4,
                          selection=KernelSelectionConfig(density_k_candidates=[5, 10], n_subsamples=3))
    resolved, selection = resolve_kernel(kernel, points)
    assert not resolved.is_auto
    assert resolved.density_k == selection.density_k in (5, 10) and resolved.delta == selection.delta
    assert (resolved.sigma is None) == (profile != "fixed_gaussian")
    fit = fit_view_geometry(points, resolved)
    assert fit.diagnostics["components"] == 1
    assert 0.0 < fit.diagnostics["lambda_2_over_lambda_3"] <= 1.0
    assert 0.0 < fit.diagnostics["leading_coordinate_share"] <= 1.0
    assert fit.kernel.density_k == resolved.density_k

    fixed = KernelConfig(profile=profile)
    assert resolve_kernel(fixed, points) == (fixed, None)
