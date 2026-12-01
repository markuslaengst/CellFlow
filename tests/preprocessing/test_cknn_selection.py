import jax
import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from cellflow.preprocessing import (
    SymmetricBandwidthKernel,
    cknn_merge_deltas,
    cknn_scales,
    select_cknn_parameters,
)


MIN_WEIGHT = 0.01 * (1 - 1e-5)  # min_link_weight, less rounding: the weakest link can sit exactly at it


@pytest.fixture
def circle():
    """A noisy circle, sampled more densely on one side."""
    rng = np.random.default_rng(3)
    angle = 2.0 * np.pi * rng.beta(2.0, 1.0, 300)
    radius = 1.0 + 0.05 * rng.standard_normal(300)
    with jax.enable_x64():
        yield np.c_[radius * np.cos(angle), radius * np.sin(angle)]


def n_components(graph):
    return connected_components(graph, directed=False)[0]


def strong_part(graph, min_weight):
    strong = graph.copy()
    strong.data[strong.data < min_weight] = 0.0
    strong.eliminate_zeros()
    return strong


def test_scales_match_the_kernel(circle):
    kernel = SymmetricBandwidthKernel(circle, profile="indicator", density_k=8, delta=1.0)
    np.testing.assert_allclose(cknn_scales(circle, 8), np.asarray(kernel.local_scales))


def test_merge_deltas_count_the_components_of_the_cknn_graph(circle):
    merges = cknn_merge_deltas(circle, 8)
    assert merges.shape == (len(circle) - 1,)
    assert np.all(np.diff(merges) <= 0)
    above = SymmetricBandwidthKernel(circle, profile="indicator", density_k=8, delta=1.01 * merges[0]).graph()
    assert n_components(above) == 1
    for c in range(1, 8):  # between two merges: c + 1 components
        delta = np.sqrt(merges[c - 1] * merges[c])
        graph = SymmetricBandwidthKernel(circle, profile="indicator", density_k=8, delta=delta).graph()
        assert n_components(graph) == c + 1


@pytest.mark.parametrize("profile", ["gaussian", "polynomial", "bump", "indicator"])
def test_selection_is_connected_on_all_subsets_with_strong_links(circle, profile):
    selection = select_cknn_parameters(circle, profile, n_subsamples=5, seed=1)
    assert selection.sigma is None
    assert selection.delta > selection.connectivity_delta
    table = selection.candidates
    assert table["selected"].sum() == 1 and table.index[table["selected"]][0] == selection.density_k
    assert table.loc[selection.density_k, "edges"] == table["edges"].min()

    kwargs = selection.kernel_kwargs()
    graph = SymmetricBandwidthKernel(circle, profile=profile, **kwargs).graph()
    assert n_components(strong_part(graph, MIN_WEIGHT)) == 1
    assert selection.weakest_link_weight >= MIN_WEIGHT
    rng = np.random.default_rng(1)  # the subsets of the selection
    for _ in range(5):
        subset = circle[np.sort(rng.choice(len(circle), 240, replace=False))]
        support = SymmetricBandwidthKernel(subset, profile="indicator", **kwargs).graph()
        assert n_components(support) == 1


def test_fixed_gaussian_sigma_keeps_the_weakest_link(circle):
    selection = select_cknn_parameters(circle, "fixed_gaussian", n_subsamples=5)
    assert selection.sigma >= selection.sigma_median
    graph = SymmetricBandwidthKernel(circle, profile="fixed_gaussian", **selection.kernel_kwargs()).graph()
    assert n_components(strong_part(graph, MIN_WEIGHT)) == 1
    assert selection.weakest_link_weight >= MIN_WEIGHT

    median_rule = select_cknn_parameters(circle, "fixed_gaussian", density_k=selection.density_k,
                                         delta=selection.delta, sigma=None, n_subsamples=0)
    assert median_rule.sigma is None
    assert median_rule.weakest_link_weight <= selection.weakest_link_weight + 1e-12


def test_a_gap_between_clusters_is_reported():
    rng = np.random.default_rng(0)
    points = np.vstack([rng.normal(0.0, 0.3, (100, 2)), rng.normal(0.0, 0.3, (60, 2)) + [6.0, 0.0]])
    selection = select_cknn_parameters(points, "gaussian", n_subsamples=3)
    graph = SymmetricBandwidthKernel(points, profile="gaussian", **selection.kernel_kwargs()).graph()
    assert n_components(graph) == 1
    assert any("split into 2 components of sizes [100, 60]" in note for note in selection.notes)


def test_fixed_parameters_and_invalid_settings(circle):
    threshold = cknn_merge_deltas(circle, 8)[0]
    fixed = select_cknn_parameters(circle, "gaussian", density_k=8, delta=1.5 * threshold, n_subsamples=2)
    assert (fixed.density_k, fixed.delta) == (8, 1.5 * threshold)
    assert list(fixed.candidates.index) == [8]
    with pytest.raises(ValueError, match="disconnected"):
        select_cknn_parameters(circle, "gaussian", density_k=8, delta=0.9 * threshold, n_subsamples=0)
    with pytest.raises(ValueError, match="needs delta='auto'"):
        select_cknn_parameters(circle, "gaussian", density_k="auto", delta=2.0)
    with pytest.raises(ValueError, match="'auto'"):
        select_cknn_parameters(circle, "gaussian", delta="automatic")
    with pytest.raises(ValueError, match="duplicate"):
        select_cknn_parameters(np.vstack([circle, circle[:10]]), "gaussian", density_k=1, delta="auto")
