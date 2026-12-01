"""Choose the CkNN kernel parameters (``density_k``, ``delta``, ``sigma``) of a point cloud for comfortable connectivity.

The choice follows Berry & Sauer, "Consistent manifold representation for topological data
analysis", Foundations of Data Science 1(1), 2019 (the CkNN paper). Page numbers refer to that version.

- The CkNN support connects ``x`` and ``y`` when ``||x - y|| < delta * sqrt(rho(x) * rho(y))``, with
  ``rho`` the distance to the ``density_k``-th nearest neighbour. ``density_k`` stays fixed at a small
  value, because ``rho`` estimates the density only "for k small, relative to N" (p. 36), and
  ``delta`` is the scale parameter.
- ``delta`` is read off the persistence of the topology over ``delta`` (p. 16). For the connected
  components this persistence is exact: two components merge at the edge weights of the minimum
  spanning tree of the rescaled distance ``||x - y|| / sqrt(rho(x) * rho(y))``
  (:func:`cknn_merge_deltas`), and the graph is connected for every ``delta`` above the largest.
- Bandwidth functions are compared by the fraction of all pairs over which the correct topology
  persists (Examples 5 and 6). The topology needed here is one component, which persists from the
  connectivity threshold on. The ``density_k`` that connects the graph with the fewest edges therefore
  keeps it over the largest fraction of pairs.

The paper leaves the actual value to tuning ("it needs to be tuned in specific examples", p. 36).
"Comfortable" is made concrete by two rules that are not in the paper:

- **Robust to sampling**: the graph must stay connected when only ``subsample_fraction`` of the points
  are kept (``n_subsamples`` random subsets, each with its own ``rho``). ``delta`` starts from the
  largest connectivity threshold over the points and the subsets.
- **No near-zero links**: the weakest link that keeps the graph connected weighs at least
  ``min_link_weight``. For the compactly supported profiles this sets how far above the threshold
  ``delta`` must lie; for ``fixed_gaussian`` it sets ``sigma``. A fixed bandwidth is not part of the
  paper, whose consistency results need the variable bandwidth ``rho``.
"""

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

__all__ = [
    "DEFAULT_DENSITY_K_CANDIDATES",
    "CkNNSelection",
    "cknn_merge_deltas",
    "cknn_scales",
    "select_cknn_parameters",
]

logger = logging.getLogger(__name__)

DEFAULT_DENSITY_K_CANDIDATES = (5, 8, 10, 12, 16, 20, 24, 32)
"""``density_k`` values tried by :func:`select_cknn_parameters`: small, as in the paper (5 and 10 in its examples)."""

AUTO = "auto"
_PROFILES = ("fixed_gaussian", "gaussian", "polynomial", "bump", "indicator")
_MAX_SPLIT_COMPONENTS = 20  # splits into more components than this are not reported
_SIGMA_FACTOR_NOTE = 3.0  # note when sigma has to exceed the median-neighbour rule by more than this factor


def _neighbor_distances(points, density_k):
    # as SymmetricBandwidthKernel: the density_k nearest neighbours, excluding the point itself
    return NearestNeighbors(n_neighbors=density_k).fit(points).kneighbors()[0]


def cknn_scales(points, density_k):
    """``rho``: the distance of every point to its ``density_k``-th nearest neighbour, excluding the point itself.

    The local scales of :class:`~cellflow.preprocessing.SymmetricBandwidthKernel`.
    """
    return _neighbor_distances(np.asarray(points, dtype=np.float64), density_k)[:, -1]


def _support_pairs(points, scales, delta):
    """Pairs ``i < j`` with ``||x_i - x_j|| < delta * sqrt(rho_i * rho_j)`` and their rescaled distances."""
    # ||x_i - x_j|| < delta sqrt(rho_i rho_j) <= delta max(rho_i, rho_j): every pair lies within delta * rho of
    # its point with the larger scale, so per-point ball queries find all of them
    neighbors = cKDTree(points).query_ball_point(points, delta * scales)
    rows = np.repeat(np.arange(len(points)), [len(n) for n in neighbors])
    cols = np.fromiter(itertools.chain.from_iterable(neighbors), dtype=np.int64, count=len(rows))
    lo, hi = np.minimum(rows, cols), np.maximum(rows, cols)
    keys = np.unique((lo * len(points) + hi)[lo != hi])
    i, j = np.divmod(keys, len(points))
    rescaled = np.linalg.norm(points[i] - points[j], axis=1) / np.sqrt(scales[i] * scales[j])
    keep = rescaled < delta
    return i[keep], j[keep], rescaled[keep]


def _spanning_tree(n_points, i, j, weights):
    """Minimum spanning tree (forest) of the graph with edges ``(i, j)``, and the number of components."""
    # scipy drops zero-weight edges; duplicate points would have them
    graph = coo_matrix((np.maximum(weights, np.finfo(np.float64).tiny), (i, j)), shape=(n_points, n_points)).tocsr()
    return minimum_spanning_tree(graph).tocoo(), connected_components(graph, directed=False)[0]


def _rescaled_spanning_tree(points, scales, delta_start=1.0, growth=1.5):
    """Minimum spanning tree of the rescaled distances over all pairs.

    It is computed on the CkNN support at a ``delta`` at which the support is connected. That support
    holds every pair with a rescaled distance below ``delta``, which includes every edge of the tree.
    """
    delta = delta_start
    while True:
        tree, n_components = _spanning_tree(len(points), *_support_pairs(points, scales, delta))
        if n_components == 1:
            return tree
        delta *= growth


def _minimax_length(points, scales, delta):
    """Longest edge on the minimum spanning tree by length of the CkNN support, or ``inf`` if it is disconnected.

    The weakest link of a fixed-Gaussian graph on this support has weight ``exp(-length^2 / (2 sigma^2))``.
    """
    i, j, _ = _support_pairs(points, scales, delta)
    tree, n_components = _spanning_tree(len(points), i, j, np.linalg.norm(points[i] - points[j], axis=1))
    return tree.data.max() if n_components == 1 else np.inf


def cknn_merge_deltas(points, density_k):
    """Persistence of the connected components of the CkNN graph over ``delta``.

    Parameters
    ----------
    points
        Distinct points of shape ``(n_points, n_features)``.
    density_k
        Neighbour index of ``rho``.

    Returns
    -------
    The ``n_points - 1`` values of ``delta`` at which two components merge, in decreasing order. The
    CkNN graph with scale ``delta`` has ``1 + (merge deltas >= delta).sum()`` components; the first
    value is the connectivity threshold.
    """
    points = np.asarray(points, dtype=np.float64)
    return np.sort(_rescaled_spanning_tree(points, cknn_scales(points, density_k)).data)[::-1]


def _max_scaled_distance_sq(profile, min_link_weight):
    """Largest ``s = ||x - y||^2 / (delta^2 rho_x rho_y)`` in the support at which the profile weight is ``>= min_link_weight``."""
    if profile == "gaussian":  # exp(-s / 2)
        return min(1.0, -2.0 * np.log(min_link_weight))
    if profile == "polynomial":  # (1 - s)^4
        return 1.0 - min_link_weight**0.25
    if profile == "bump":  # exp(1 - 1 / (1 - s))
        return 1.0 - 1.0 / (1.0 - np.log(min_link_weight))
    return 1.0  # indicator: weight 1; fixed_gaussian: the weight does not depend on s (see sigma)


def _profile_weight(profile, scaled_distance_sq):
    s = scaled_distance_sq
    if profile == "gaussian":
        return np.exp(-0.5 * s)
    if profile == "polynomial":
        return max(1.0 - s, 0.0) ** 4
    if profile == "bump":
        return np.exp(1.0 - 1.0 / (1.0 - s)) if s < 1.0 else 0.0
    return 1.0


@dataclass
class CkNNSelection:
    """Result of :func:`select_cknn_parameters`.

    Attributes
    ----------
    density_k, delta, sigma
        The kernel parameters, for :class:`~cellflow.preprocessing.SymmetricBandwidthKernel` and
        :func:`~cellflow.preprocessing.fit_kernel_nystroem`. ``sigma`` is :obj:`None` (the median rule)
        unless the profile is ``fixed_gaussian`` and ``sigma`` was selected or given.
    profile
        The kernel profile the parameters were chosen for.
    candidates
        One row per tried ``density_k``: its connectivity threshold, the median and largest threshold
        over the subsets, its ``delta``, and the edges and degrees of its CkNN support at that ``delta``.
    merge_deltas
        :func:`cknn_merge_deltas` at the selected ``density_k``.
    sigma_median
        ``fixed_gaussian`` only: the median distance of the points to their ``density_k`` nearest neighbours.
    weakest_link_weight
        The weight of the weakest link that keeps the graph connected, i.e. the largest weight ``w`` at
        which the edges of weight ``>= w`` still connect the graph.
    notes
        Warnings about the choice, also logged.
    """

    density_k: int
    delta: float
    sigma: float | None
    profile: str
    candidates: pd.DataFrame
    merge_deltas: np.ndarray
    sigma_median: float | None = None
    weakest_link_weight: float = np.nan
    notes: list[str] = field(default_factory=list)

    @property
    def connectivity_delta(self):
        """The smallest ``delta`` at which the CkNN graph of all points is connected (it needs ``delta`` above it)."""
        return float(self.merge_deltas[0])

    def kernel_kwargs(self):
        """``{"density_k": ..., "delta": ..., "sigma": ...}``."""
        return {"density_k": self.density_k, "delta": self.delta, "sigma": self.sigma}

    def summary(self):
        """The chosen parameters and the connectivity diagnostics, as plain values."""
        return {
            "profile": self.profile, "density_k": self.density_k, "delta": self.delta, "sigma": self.sigma,
            "sigma_median": self.sigma_median, "connectivity_delta": self.connectivity_delta,
            "robust_delta": float(self.candidates.loc[self.density_k, "subsample threshold (max)"]),
            "weakest_link_weight": float(self.weakest_link_weight), "notes": list(self.notes),
        }


def _check_auto(name, value, kind):
    if isinstance(value, str):
        if value != AUTO:
            raise ValueError(f"{name} must be {kind} or {AUTO!r}, got {value!r}.")
        return True
    return False


def _split_note(tree, merge_deltas, delta):
    """A note if, by the paper's rule, a split into several components is more persistent than the connected graph."""
    ratios = merge_deltas[:-1] / merge_deltas[1:]
    if not len(ratios):
        return None
    ratios = ratios[: _MAX_SPLIT_COMPONENTS - 1]
    c = int(np.argmax(ratios)) + 2  # components on the longest plateau
    if ratios[c - 2] <= delta / merge_deltas[0]:
        return None
    middle = np.sqrt(merge_deltas[c - 2] * merge_deltas[c - 1])  # inside the plateau
    keep = tree.data < middle
    forest = coo_matrix((np.ones(keep.sum()), (tree.row[keep], tree.col[keep])), shape=tree.shape)
    sizes = np.sort(np.bincount(connected_components(forest, directed=False)[1]))[::-1]
    return (f"By the paper's rule (the longest range of delta with the same topology), the data split into {c} "
            f"components of sizes {sizes.tolist()}: that split persists over delta in "
            f"[{merge_deltas[c - 1]:.3g}, {merge_deltas[c - 2]:.3g}) (a factor {ratios[c - 2]:.2f}), longer than "
            f"the connected graph from its threshold {merge_deltas[0]:.3g} up to delta = {delta:.3g} "
            f"(a factor {delta / merge_deltas[0]:.2f}). The connected graph bridges a gap in the data.")


def select_cknn_parameters(
    points,
    profile="gaussian",
    *,
    density_k=AUTO,
    delta=AUTO,
    sigma=AUTO,
    density_k_candidates=DEFAULT_DENSITY_K_CANDIDATES,
    subsample_fraction=0.8,
    n_subsamples=20,
    min_link_weight=0.01,
    margin=1.05,
    seed=0,
):
    """Choose ``density_k``, ``delta`` and (``fixed_gaussian``) ``sigma`` so that the kernel graph is comfortably connected.

    See the module docstring for the background. For every candidate ``density_k``:

    1. the connectivity threshold of the CkNN graph of all points and of ``n_subsamples`` random
       subsets of ``subsample_fraction`` of them (exact, from :func:`cknn_merge_deltas`);
    2. ``delta`` = the largest of these thresholds × the larger of ``margin`` and the factor at which
       the profile weight of the weakest link is ``min_link_weight``;
    3. the edges of the CkNN support at that ``delta``.

    The selected ``density_k`` has the fewest edges (ties go to the smaller ``density_k``). For
    ``fixed_gaussian``, ``sigma`` is the median neighbour distance, raised where necessary so that the
    weakest link of the graph and of every subset weighs at least ``min_link_weight``.

    Parameters
    ----------
    points
        Distinct points of shape ``(n_points, n_features)``, e.g. the graph points of a view.
    profile
        Kernel profile of :class:`~cellflow.preprocessing.SymmetricBandwidthKernel`.
    density_k
        ``"auto"`` or a fixed neighbour index. ``"auto"`` needs ``delta="auto"``.
    delta
        ``"auto"`` or a fixed CkNN scale; a fixed one must connect the graph of all points.
    sigma
        ``fixed_gaussian`` only: ``"auto"``, a fixed bandwidth, or :obj:`None` for the median rule of
        :class:`~cellflow.preprocessing.SymmetricBandwidthKernel`. Other profiles get :obj:`None`.
    density_k_candidates
        The values tried for ``density_k="auto"``; those not below the subset size are skipped.
    subsample_fraction, n_subsamples
        The graph must stay connected on ``n_subsamples`` random subsets of this fraction of the points.
        Smaller fractions and more subsets demand more connectivity.
    min_link_weight
        Smallest weight of the weakest link that keeps the graph connected.
    margin
        ``delta`` is at least ``margin`` × the largest threshold, against rounding at the support boundary.
    seed
        Seed of the subsets.

    Returns
    -------
    :class:`CkNNSelection`.

    Raises
    ------
    ValueError
        For invalid settings, duplicate points, or a fixed ``delta`` at which the graph is disconnected.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or len(points) < 3 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite two-dimensional array with at least three points.")
    if profile not in _PROFILES:
        raise ValueError(f"profile must be one of {_PROFILES}, got {profile!r}.")
    auto_k = _check_auto("density_k", density_k, "an integer")
    auto_delta = _check_auto("delta", delta, "a positive number")
    auto_sigma = _check_auto("sigma", sigma, "a positive number, None")
    if auto_k and not auto_delta:
        raise ValueError("density_k='auto' needs delta='auto': each density_k is judged at its own delta.")
    if not auto_delta and not (np.isfinite(delta) and delta > 0):
        raise ValueError(f"delta must be positive, got {delta!r}.")
    if not 0.0 < subsample_fraction <= 1.0 or n_subsamples < 0:
        raise ValueError("subsample_fraction must lie in (0, 1] and n_subsamples must be non-negative.")
    if not 0.0 < min_link_weight < 1.0 or margin < 1.0:
        raise ValueError("min_link_weight must lie in (0, 1) and margin must be at least 1.")

    n_points = len(points)
    subset_size = int(round(subsample_fraction * n_points))
    candidates = sorted(set(int(k) for k in density_k_candidates)) if auto_k else [int(density_k)]
    candidates = [k for k in candidates if 1 <= k < min(subset_size, n_points)]
    if not candidates:
        raise ValueError(f"No density_k candidate is below the subset size {subset_size}.")
    rng = np.random.default_rng(seed)
    subsets = [np.sort(rng.choice(n_points, subset_size, replace=False)) for _ in range(n_subsamples)]
    delta_factor = max(margin, 1.0 / np.sqrt(_max_scaled_distance_sq(profile, min_link_weight)))

    rows, trees = {}, {}
    for k in candidates:
        scales = cknn_scales(points, k)
        if np.any(scales <= 0):
            raise ValueError(f"density_k={k}: some points have a zero scale; remove duplicate points first.")
        tree = _rescaled_spanning_tree(points, scales)
        threshold = float(tree.data.max())
        subset_thresholds = np.array([
            _rescaled_spanning_tree(points[s], cknn_scales(points[s], k), delta_start=threshold).data.max()
            for s in subsets
        ])
        robust = max(threshold, subset_thresholds.max(initial=threshold))
        k_delta = delta_factor * robust if auto_delta else float(delta)
        i, j, _ = _support_pairs(points, scales, k_delta)
        degree = np.bincount(np.r_[i, j], minlength=n_points)
        rows[k] = {
            "connectivity threshold": threshold,
            "subsample threshold (median)": float(np.median(subset_thresholds)) if n_subsamples else np.nan,
            "subsample threshold (max)": robust,
            "delta": k_delta,
            "edges": len(i),
            "edge fraction": len(i) / (n_points * (n_points - 1) / 2),
            "mean degree": degree.mean(),
            "min degree": int(degree.min()),
        }
        trees[k] = tree
        logger.debug("density_k=%d: threshold %.3f, robust %.3f, delta %.3f, %d edges", k, threshold, robust,
                     k_delta, len(i))

    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("density_k")
    k = int(table["edges"].idxmin())  # idxmin returns the first, i.e. the smallest density_k, on ties
    table["selected"] = table.index == k
    chosen_delta = float(table.loc[k, "delta"])
    tree = trees[k]
    merge_deltas = np.sort(tree.data)[::-1]
    notes = []

    if merge_deltas[0] >= chosen_delta:
        raise ValueError(f"density_k={k}, delta={chosen_delta:g}: the CkNN graph is disconnected; it needs delta "
                         f"above {merge_deltas[0]:.4g}.")
    if not auto_delta and chosen_delta < table.loc[k, "subsample threshold (max)"]:
        notes.append(f"delta = {chosen_delta:.3g} connects all points but not every subset of "
                     f"{subsample_fraction:g} of them (that needs delta above "
                     f"{table.loc[k, 'subsample threshold (max)']:.3g}).")
    split = _split_note(tree, merge_deltas, chosen_delta)
    if split:
        notes.append(split)

    # fixed-Gaussian bandwidth: the weakest link of the support's minimax tree
    sigma_median, chosen_sigma = None, None
    if profile == "fixed_gaussian":
        neighbor_distances = _neighbor_distances(points, k)
        sigma_median = float(np.median(neighbor_distances[neighbor_distances > 0]))
        longest = _minimax_length(points, neighbor_distances[:, -1], chosen_delta)
        if auto_sigma:
            subset_longest = [_minimax_length(points[s], cknn_scales(points[s], k), chosen_delta) for s in subsets]
            disconnected = int(np.sum(np.isinf(subset_longest)))
            if disconnected:
                notes.append(f"sigma ignores {disconnected} of {n_subsamples} subsets, which are disconnected at "
                             f"delta = {chosen_delta:.3g}.")
            required = max(longest, max((x for x in subset_longest if np.isfinite(x)), default=longest))
            chosen_sigma = max(sigma_median, required / np.sqrt(-2.0 * np.log(min_link_weight)))
            factor = chosen_sigma / sigma_median
            if factor > _SIGMA_FACTOR_NOTE:
                notes.append(f"sigma = {chosen_sigma:.3g} is {factor:.1f} x the median neighbour distance "
                             f"{sigma_median:.3g}: the longest link the graph needs is {required:.3g}, so a single "
                             "bandwidth that keeps it smooths over the dense regions. The variable-bandwidth Gaussian "
                             "(profile 'gaussian', the paper's weighting) adapts to the density instead.")
        else:
            chosen_sigma = None if sigma is None else float(sigma)
        weakest = float(np.exp(-(longest**2) / (2.0 * (chosen_sigma or sigma_median) ** 2)))
        if weakest < min_link_weight:
            notes.append(f"The weakest link that keeps the graph connected weighs {weakest:.2g} (length "
                         f"{longest:.3g} at sigma = {chosen_sigma or sigma_median:.3g}), below {min_link_weight:g}.")
    else:
        weakest = float(_profile_weight(profile, (merge_deltas[0] / chosen_delta) ** 2))
        if weakest < min_link_weight:
            notes.append(f"The weakest link that keeps the graph connected weighs {weakest:.2g}, "
                         f"below {min_link_weight:g}.")

    for note in notes:
        logger.warning(note)
    logger.info("CkNN selection (%s): density_k=%d, delta=%.4g%s; connectivity threshold %.4g, weakest link %.3g",
                profile, k, chosen_delta, f", sigma={chosen_sigma:.4g}" if chosen_sigma is not None else "",
                merge_deltas[0], weakest)
    return CkNNSelection(k, chosen_delta, chosen_sigma, profile, table, merge_deltas, sigma_median, weakest, notes)
