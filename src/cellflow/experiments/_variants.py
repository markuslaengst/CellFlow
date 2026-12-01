"""Building and training the compared models: a flow (RFM or FM) and a coupling (biharmonic, Euclidean, none) each."""

import logging

import jax
import optax
import pandas as pd
from ott.geometry import costs

from cellflow.experiments._geometry import velocity_cap
from cellflow.model._transport import count_parameters, prepare_transport_model
from cellflow.training._utils import loss_summary, train_timed
from cellflow.utils import make_entropic_match_fn, match_independent

__all__ = [
    "TARGET_KEY",
    "architecture_kwargs",
    "build_variant",
    "load_params",
    "make_match_fn",
    "make_optimizer",
    "save_params",
    "train_variants",
]

logger = logging.getLogger(__name__)

TARGET_KEY = "target"
"""``obs`` column that flags the target cells of the training AnnData."""

SOLVERS = {"rfm": "otrfm", "fm": "otfm"}

RFM_SOLVER_KEYS = (
    "interpolation_steps", "project_to_manifold", "min_gradient_norm_sq", "time_epsilon",
    "velocity_scale", "loss_mode", "trajectory_end_time",
)
"""Fields of :class:`~cellflow.experiments.RFMConfig` passed to the solver as they are."""


def _tuples(value):
    # lists of numbers (layer sizes) become tuples, as in prepare_model's defaults; lists of layer specs stay lists
    if isinstance(value, dict):
        return {key: _tuples(v) for key, v in value.items()}
    if isinstance(value, list):
        items = [_tuples(v) for v in value]
        return tuple(items) if all(isinstance(v, int | float) for v in items) else items
    return value


def architecture_kwargs(model):
    """``prepare_model`` keyword arguments from the ``model`` section; ``vf_act_fn`` names a ``jax.nn`` function."""
    kwargs = _tuples(dict(model))
    if isinstance(kwargs.get("vf_act_fn"), str):
        kwargs["vf_act_fn"] = getattr(jax.nn, kwargs["vf_act_fn"])
    return kwargs


def make_optimizer(training):
    """``optax.<training.optimizer>(training.learning_rate, **training.optimizer_kwargs)``.

    Wrapped in ``optax.MultiSteps(..., every_k_schedule=training.gradient_accumulation_steps)`` when
    that is above 1, as in CellFlow's default ``optax.MultiSteps(optax.adam(5e-5), 20)``.
    """
    optimizer = getattr(optax, training.optimizer)(training.learning_rate, **training.optimizer_kwargs)
    if training.gradient_accumulation_steps > 1:
        optimizer = optax.MultiSteps(optimizer, every_k_schedule=training.gradient_accumulation_steps)
    return optimizer


def make_match_fn(coupling, ot, nystroem=None):
    """The batch coupling of a variant.

    ``"biharmonic"``: entropic OT on the Nyström embedding (the Euclidean cost there is the
    biharmonic distance); ``"euclidean"``: entropic OT on the coordinates; ``"independent"``: no OT.
    """
    if coupling == "independent":
        return match_independent
    cost_fn = costs.Euclidean() if ot.cost == "euclidean" else costs.SqEuclidean()
    embed = jax.jit(jax.vmap(nystroem.extend_point)) if coupling == "biharmonic" else None
    return make_entropic_match_fn(
        ot.epsilon, embed=embed, cost_fn=cost_fn, scale_cost=ot.scale_cost, tau_a=ot.tau_a, tau_b=ot.tau_b,
        threshold=ot.threshold, max_iterations=ot.max_iterations,
    )


def build_variant(variant, config, train_adata, geometry):
    """A ``CellFlow`` model for ``variant`` on ``train_adata``, ready to train.

    All variants share the network (``config.model``), optimizer and seed. RFM variants interpolate
    with the view's Nyström extension, clip (``projection_fn``) and speed cap; FM variants use
    ``config.fm.probability_path`` (by default the zero-noise straight path).
    """
    rfm, fm, ot = config.variant_settings(variant)
    common = {
        **architecture_kwargs(config.model),
        "match_fn": make_match_fn(variant.coupling, ot, geometry.nystroem),
        "optimizer": make_optimizer(config.training),
        "seed": config.training.seed,
    }
    if variant.flow == "rfm":
        solver_kwargs = {key: getattr(rfm, key) for key in RFM_SOLVER_KEYS}
        solver_kwargs.update(projection_fn=geometry.projection_fn,
                             max_velocity_norm=velocity_cap(rfm, geometry.mean_distance))
        return prepare_transport_model(train_adata.copy(), SOLVERS["rfm"], TARGET_KEY, **common,
                                       nystroem=geometry.nystroem, solver_kwargs=solver_kwargs)
    return prepare_transport_model(train_adata.copy(), SOLVERS["fm"], TARGET_KEY, **common,
                                   probability_path=dict(fm.probability_path))


def train_variants(models, training):
    """Train every model; returns ``(losses, seconds, table)``."""
    losses, seconds = {}, {}
    for name, model in models.items():
        logger.info("Training %s", name)
        losses[name], seconds[name] = train_timed(model, training.num_iterations, training.batch_size,
                                                  valid_freq=training.valid_freq)
        logger.info("%s: %.1fs; %s", name, seconds[name], loss_summary(losses[name]))
    table = pd.DataFrame({
        "training_seconds": seconds,
        "mean_loss_first_25": {name: values[:25].mean() for name, values in losses.items()},
        "mean_loss_last_25": {name: values[-25:].mean() for name, values in losses.items()},
        "parameters": {name: count_parameters(model) for name, model in models.items()},
    }).loc[list(models)]
    return losses, seconds, table


def save_params(model, path):
    """Write the inference parameters of ``model`` (``flax.serialization`` msgpack)."""
    from flax import serialization

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.to_bytes(model.solver.vf_state_inference.params))


def load_params(model, path):
    """Restore parameters written by :func:`save_params` into ``model``'s inference state and return them.

    ``model`` must be built with the same configuration (e.g. with :func:`build_variant`).
    """
    from flax import serialization

    params = serialization.from_bytes(model.solver.vf_state_inference.params, path.read_bytes())
    model.solver.vf_state_inference = model.solver.vf_state_inference.replace(params=params)
    model.solver.vf_state = model.solver.vf_state.replace(params=params)
    model.solver.is_trained = True
    return params
