from typing import Any, Literal

import jax
import jax.numpy as jnp
from ott.geometry import costs, pointcloud
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn

ScaleCost_t = float | Literal["mean", "max_cost", "median"]

__all__ = ["match_linear", "match_independent", "make_entropic_match_fn", "default_prng_key"]


def match_linear(
    source_batch: jnp.ndarray,
    target_batch: jnp.ndarray,
    cost_fn: costs.CostFn | None = costs.SqEuclidean(),
    epsilon: float | None = 1.0,
    scale_cost: ScaleCost_t = "mean",
    tau_a: float = 1.0,
    tau_b: float = 1.0,
    threshold: float | None = None,
    **kwargs: Any,
) -> jnp.ndarray:
    """Compute solution to a linear OT problem.

    Parameters
    ----------
    source_batch
        Source point cloud of shape ``[n, d]``.
    target_batch
        Target point cloud of shape ``[m, d]``.
    cost_fn
        Cost function to use for the linear OT problem.
    epsilon
        Regularization parameter.
    scale_cost
        Scaling of the cost matrix.
    tau_a
        Parameter in :math:`(0, 1]` that defines how unbalanced the problem is
        in the source distribution. If :math:`1`, the problem is balanced in the source distribution.
    tau_b
        Parameter in :math:`(0, 1]` that defines how unbalanced the problem is in the target
        distribution. If :math:`1`, the problem is balanced in the target distribution.
    threshold
        Convergence criterion for the Sinkhorn algorithm.
    kwargs
        Additional arguments for :class:`ott.solvers.linear.sinkhorn.Sinkhorn`.

    Returns
    -------
    Optimal transport matrix between ``'source_batch'`` and ``'target_batch'``.
    """
    if threshold is None:
        threshold = 1e-3 if (tau_a == 1.0 and tau_b == 1.0) else 1e-2
    geom = pointcloud.PointCloud(
        source_batch,
        target_batch,
        cost_fn=cost_fn,
        epsilon=epsilon,
        scale_cost=scale_cost,
    )
    problem = linear_problem.LinearProblem(geom, tau_a=tau_a, tau_b=tau_b)
    solver = sinkhorn.Sinkhorn(threshold=threshold, **kwargs)
    out = solver(problem)
    return out.matrix


def match_independent(source_batch: jnp.ndarray, target_batch: jnp.ndarray) -> jnp.ndarray:
    """The independent coupling: uniform weight ``1 / (n m)`` on every source-target pair.

    Use it as ``match_fn`` to train without OT; the batches are then re-paired at random.
    """
    n, m = source_batch.shape[0], target_batch.shape[0]
    return jnp.full((n, m), 1.0 / (n * m), dtype=source_batch.dtype)


def make_entropic_match_fn(
    epsilon: float,
    embed: Any | None = None,
    cost_fn: costs.CostFn | None = None,
    scale_cost: ScaleCost_t = "mean",
    tau_a: float = 1.0,
    tau_b: float = 1.0,
    threshold: float = 1e-5,
    max_iterations: int = 5000,
):
    """Entropic OT matching (:func:`match_linear`), optionally in an embedding of the points.

    Parameters
    ----------
    epsilon
        Entropic regularization, relative to the scaled cost (``scale_cost="mean"``: the mean batch cost).
    embed
        Map applied to both batches before the cost, e.g. ``jax.vmap(nystroem.extend_point)``. With a
        Nyström embedding in biharmonic spectral coordinates, the Euclidean cost is the biharmonic
        distance. If :obj:`None`, the points are matched in their own coordinates.
    cost_fn
        Cost on the (embedded) points. If :obj:`None`, the unsquared Euclidean distance.
    scale_cost, tau_a, tau_b, threshold
        See :func:`match_linear`. ``tau_a``, ``tau_b`` < 1 give unbalanced OT.
    max_iterations
        Maximal number of Sinkhorn iterations.

    Returns
    -------
    A function ``(source_batch, target_batch) -> coupling``.
    """
    embed = (lambda points: points) if embed is None else embed
    cost_fn = costs.Euclidean() if cost_fn is None else cost_fn

    def match(source_batch, target_batch):
        return match_linear(
            embed(jnp.asarray(source_batch)),
            embed(jnp.asarray(target_batch)),
            cost_fn=cost_fn,
            epsilon=epsilon,
            scale_cost=scale_cost,
            tau_a=tau_a,
            tau_b=tau_b,
            threshold=threshold,
            max_iterations=max_iterations,
        )

    return match


def default_prng_key(rng: jax.Array | None) -> jax.Array:
    """Get the default PRNG key.

    Parameters
    ----------
    rng: PRNG key.

    Returns
    -------
      If ``rng = None``, returns the default PRNG key. Otherwise, it returns
      the unmodified ``rng`` key.
    """
    return jax.random.key(0) if rng is None else rng
