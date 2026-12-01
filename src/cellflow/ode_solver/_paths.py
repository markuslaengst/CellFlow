"""Integrating flows: Euler paths of an exact RFM field, and the learned field of a trained ``CellFlow`` model.

The learned-field helpers use the model's inference state, its single training condition and
deterministic condition-encoder noise, exactly as :meth:`cellflow.model.CellFlow.predict` does, but
accept arbitrary start points (e.g. held-out cells) and expose intermediate states and solver steps.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "evaluate_learned_field",
    "inference_inputs",
    "integrate_euler_paths",
    "integrate_learned_paths",
    "predict_from",
]


def integrate_euler_paths(interpolator, starts, target, final_time, steps):
    """Euler-integrate the RFM field from ``t=0`` to ``final_time`` towards one target.

    Each step is ``x ← project(x + h u_t(x))``.

    Parameters
    ----------
    interpolator
        A :class:`~cellflow.ode_solver.RFMInterpolation` (or anything with ``u_t`` and ``project``).
    starts
        Start points, shape ``(n, d)``.
    target
        The common target point, shape ``(d,)``.
    final_time
        End time of the integration.
    steps
        Number of Euler steps.

    Returns
    -------
    ``(path, proposed)`` with shapes ``(steps + 1, n, d)`` (including the starts) and
    ``(steps, n, d)`` (states before projection).
    """
    starts = jnp.asarray(starts)
    targets = jnp.broadcast_to(jnp.asarray(target), starts.shape)
    time_step = final_time / steps
    step_times = np.linspace(0.0, final_time, steps + 1, dtype=np.float32)[:-1]

    def integrate(initial):
        def step(state, current_time):
            proposed = state + time_step * interpolator.u_t(state, targets, current_time)
            next_state = interpolator.project(proposed)
            return next_state, (next_state, proposed)

        _, (path, proposed_path) = jax.lax.scan(step, initial, jnp.asarray(step_times))
        return jnp.concatenate((initial[None], path), axis=0), proposed_path

    path, proposed = jax.jit(integrate)(starts)
    return np.asarray(path), np.asarray(proposed)


def inference_inputs(model):
    """Inference state, the single target condition, and deterministic encoder noise, as in ``predict``."""
    state = model.solver.vf_state_inference
    condition = {key: jnp.asarray(values[:1]) for key, values in model.train_data.condition_data.items()}
    encoder_noise = jnp.zeros((1, model.solver.vf.condition_embedding_dim))
    return state, condition, encoder_noise


def _require_trained(model):
    if not model.solver.is_trained:
        raise ValueError("Train the model first.")


def evaluate_learned_field(model, positions, times):
    """``v_θ(t, x | target)`` with inference weights and dropout disabled.

    ``times`` is a scalar or one time per position, shape ``(n, 1)``.
    """
    _require_trained(model)
    state, condition, encoder_noise = inference_inputs(model)
    positions = jnp.asarray(positions)
    times = jnp.broadcast_to(jnp.asarray(times, dtype=positions.dtype), (positions.shape[0], 1))

    @jax.jit
    def evaluate(query_times, query_positions):
        return state.apply_fn(
            {"params": state.params}, query_times, query_positions, condition, encoder_noise=encoder_noise,
            train=False,
        )[0]

    velocities = np.asarray(evaluate(times, positions))
    if not np.all(np.isfinite(velocities)):
        raise ValueError("The learned field contains non-finite velocities.")
    return velocities


def _diffrax_limits(max_steps):
    # max_steps=None in diffrax means "unbounded"; here it means "diffrax's default".
    return {} if max_steps is None else {"max_steps": int(max_steps)}


def predict_from(model, starts, max_steps=None):
    """Push any start points through ``solver.predict`` with the single training condition.

    Uses the predictor's Tsit5 solver and tolerances (PID, ``rtol = atol = 1e-5``). ``max_steps``
    raises diffrax's limit of adaptive steps per point (default 4,096).
    """
    _, condition, _ = inference_inputs(model)
    starts = np.asarray(starts, dtype=np.float32)
    predicted = np.asarray(model.solver.predict(starts, condition, **_diffrax_limits(max_steps)))
    if predicted.shape != starts.shape or not np.all(np.isfinite(predicted)):
        raise ValueError(f"Prediction failed: shape {predicted.shape}, finite {np.isfinite(predicted).all()}.")
    return predicted


def integrate_learned_paths(model, starts, save_times, rtol=1e-5, atol=1e-5, check_prediction=True, max_steps=None):
    """Integrate the learned field from each start with the predictor's Tsit5 settings, saving all times.

    Parameters
    ----------
    model
        A trained ``CellFlow`` model with a single condition.
    starts
        Start points, shape ``(n, d)``.
    save_times
        Times at which the states are saved, within ``[0, 1]``.
    rtol, atol
        Tolerances of the PID step-size controller.
    check_prediction
        Require the endpoints to match :func:`predict_from` (only meaningful if ``save_times`` ends at 1).
    max_steps
        Limit of adaptive steps per start; :obj:`None` keeps diffrax's default of 4,096.

    Returns
    -------
    ``(paths, solver_steps)`` with paths of shape ``(n, len(save_times), d)``.
    """
    _require_trained(model)
    state, condition, encoder_noise = inference_inputs(model)
    starts = np.asarray(starts, dtype=np.float32)
    limits = _diffrax_limits(max_steps)

    def velocity(t, position, params):
        return state.apply_fn({"params": params}, t, position, condition, encoder_noise, train=False)[0]

    def integrate_one(params, start):
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(velocity), solver=diffrax.Tsit5(), t0=0.0, t1=1.0, dt0=None, y0=start, args=params,
            stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
            saveat=diffrax.SaveAt(ts=jnp.asarray(save_times)), **limits,
        )
        return solution.ys, solution.stats["num_steps"]

    paths, steps = jax.jit(jax.vmap(integrate_one, in_axes=(None, 0)))(state.params, jnp.asarray(starts))
    paths = np.asarray(paths)
    if paths.shape != (len(starts), len(save_times), starts.shape[1]) or not np.all(np.isfinite(paths)):
        raise ValueError(f"Path integration failed: shape {paths.shape}, finite {np.isfinite(paths).all()}.")
    np.testing.assert_allclose(paths[:, 0], starts, rtol=1e-6, atol=1e-6)
    if check_prediction:
        np.testing.assert_allclose(paths[:, -1], predict_from(model, starts, max_steps), rtol=1e-4, atol=1e-4)
    return paths, np.asarray(steps)
