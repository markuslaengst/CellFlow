"""The data domain without an analytic manifold: the kernel graph points and their CkNN support."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

__all__ = ["CellCloud"]


@dataclass
class CellCloud:
    """The data domain without an analytic manifold: the graph points and their kernel support.

    A point is *supported* when the fitted kernel gives it at least one non-zero affinity, i.e. it
    lies within the CkNN support of some construction point. Unsupported points have no Nyström
    embedding gradient, so RFM cannot move them. Log-expression is non-negative, so
    :meth:`project` clips to the non-negative orthant.

    Parameters
    ----------
    construction_points
        The graph points, shape ``(n_points, n_features)``.
    kernel
        The fitted :class:`~cellflow.preprocessing._kernels.SymmetricBandwidthKernel`; its
        ``local_scales`` and ``delta`` define the support.
    name
        Name used in diagnostics.
    """

    construction_points: np.ndarray
    kernel: object
    name: str = "cell support"

    def __post_init__(self):
        self.construction_points = np.asarray(self.construction_points, dtype=np.float64)
        self.tree = cKDTree(self.construction_points)
        self.local_scales = np.asarray(self.kernel.local_scales, dtype=np.float64)
        self.delta = float(self.kernel.delta)

    @staticmethod
    def project(points):
        """Clip to the non-negative orthant."""
        return jnp.maximum(points, 0.0)

    def nearest_distance(self, points):
        """Euclidean distance of each point to its nearest construction point."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.construction_points.shape[1])
        return self.tree.query(points)[0]

    def support_ratio(self, points, k=32):
        """``min_j ||x - x_j|| / (δ ρ_j)`` over the ``k`` nearest construction points: < 1 means supported.

        This is the training-point side of the CkNN support; the query bandwidth only matters near
        the support boundary.
        """
        shape = np.shape(points)[:-1]
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.construction_points.shape[1])
        distances, ids = self.tree.query(points, k=k)
        return (distances / (self.delta * self.local_scales[ids])).min(axis=1).reshape(shape)

    def contains(self, points, tol=0.0):
        """Whether each point lies inside the kernel support."""
        return self.support_ratio(points) < 1.0 + tol

    def negative_fraction(self, points):
        """Fraction of points with a negative coordinate."""
        return float(np.mean(np.any(np.asarray(points) < -1e-6, axis=-1)))

    def diverged_fraction(self, points, factor=2.0):
        """Fraction of points with a coordinate beyond ``factor`` times the largest construction coordinate.

        Such points have left the data entirely; a few of them dominate mean-based metrics.
        """
        limit = factor * float(np.abs(self.construction_points).max())
        return float(np.mean(np.any(np.abs(np.asarray(points)) > limit, axis=-1)))
