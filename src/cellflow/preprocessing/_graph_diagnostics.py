"""Diagnostics of symmetric bandwidth kernel graphs: connectivity, bandwidth sweeps and drawable edge subsets."""

import numpy as np
import pandas as pd
from scipy.sparse import diags, triu
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse.linalg import eigsh

from cellflow.preprocessing._kernels import SymmetricBandwidthKernel

__all__ = [
    "backdrop_edges",
    "laplacian_lambda_2",
    "lost_support_edges",
    "sigma_sweep",
    "strongest_edges",
    "support_graph",
]


def laplacian_lambda_2(graph):
    """Smallest non-trivial eigenvalue of the unnormalized Laplacian ``L = D - W``.

    It is zero (to numerical precision) when the graph is disconnected, and small when it has a bottleneck.
    """
    degree = np.asarray(graph.sum(axis=1)).ravel()
    laplacian = (diags(degree) - graph).tocsc()
    eigenvalues = np.sort(eigsh(laplacian, k=3, sigma=-1e-8, which="LM", return_eigenvectors=False))
    return eigenvalues[1]


def support_graph(points, *, density_k, delta):
    """The CkNN support ``||x - y||^2 < δ² ρ_x ρ_y`` as a graph with unit weights."""
    return SymmetricBandwidthKernel(points, profile="indicator", density_k=density_k, delta=delta).graph()


def sigma_sweep(points, factors, *, density_k, delta):
    """Fixed-Gaussian graphs with ``factor ×`` the default bandwidth, on the same CkNN support.

    The default bandwidth is the median distance of the points to their ``density_k`` nearest
    neighbours. Returns one row per factor: the support edges whose weight underflows to zero,
    the connected components, the four largest components, the smallest degree and ``lambda_2``.
    """
    n_support = support_graph(points, density_k=density_k, delta=delta).nnz // 2
    default_sigma = SymmetricBandwidthKernel(points, profile="fixed_gaussian", density_k=density_k, delta=delta).sigma
    rows = {}
    for factor in factors:
        graph = SymmetricBandwidthKernel(
            points, profile="fixed_gaussian", sigma=factor * default_sigma, density_k=density_k, delta=delta
        ).graph()
        n_components, labels = connected_components(graph, directed=False)
        degree = np.asarray(graph.sum(axis=1)).ravel()
        rows[f"{factor:g} × sigma = {factor * default_sigma:.3f}"] = {
            "zero-weight CkNN edges": n_support - graph.nnz // 2,
            "components": n_components,
            "largest components": str(np.sort(np.bincount(labels))[::-1][:4].tolist()),
            "min degree": degree.min(),
            "lambda_2": laplacian_lambda_2(graph),
        }
    return pd.DataFrame(rows).T


def strongest_edges(graph, per_node=4):
    """Union of every node's ``per_node`` heaviest edges, as ``(i, j, weight)`` with ``i < j``."""
    graph = graph.tocsr()
    pairs = []
    for i in range(graph.shape[0]):
        lo, hi = graph.indptr[i], graph.indptr[i + 1]
        top = np.argsort(graph.data[lo:hi])[::-1][:per_node]
        pairs += [(min(i, j), max(i, j)) for j in graph.indices[lo:hi][top]]
    pairs = np.unique(np.asarray(pairs), axis=0)
    return pairs[:, 0], pairs[:, 1], np.asarray(graph[pairs[:, 0], pairs[:, 1]]).ravel()


def lost_support_edges(graph, support):
    """Edges of ``support`` without weight in ``graph`` (e.g. underflow to zero), as ``(i, j)`` with ``i < j``."""
    lost = triu((support > 0).astype(np.int8) - (graph > 0).astype(np.int8), k=1).tocoo()
    return lost.row[lost.data > 0], lost.col[lost.data > 0]


def backdrop_edges(graph, points, per_node=4):
    """Each node's ``per_node`` heaviest edges plus the minimum spanning tree by edge length.

    The returned subgraph is connected like the full graph, so long edges through sparse regions,
    which the heaviest edges alone leave out, stay visible when it is drawn.
    """
    graph = graph.tocsr()
    a, b, _ = strongest_edges(graph, per_node)
    length = graph.tocoo(copy=True)
    length.data = np.linalg.norm(points[length.row] - points[length.col], axis=1)
    tree = minimum_spanning_tree(length.tocsr()).tocoo()
    pairs = np.unique(np.vstack([np.c_[a, b], np.sort(np.c_[tree.row, tree.col], axis=1)]), axis=0)
    return pairs[:, 0], pairs[:, 1]
