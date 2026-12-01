"""Helpers for training ``CellFlow`` models outside the callback-driven validation loop."""

import time

import numpy as np

__all__ = ["loss_summary", "train_timed"]


def train_timed(model, num_iterations, batch_size, valid_freq=100):
    """Train with ``CellFlow.train`` and return ``(losses, seconds)``.

    Raises if the loss history is incomplete or non-finite.
    """
    started = time.perf_counter()
    model.train(num_iterations=num_iterations, batch_size=batch_size, valid_freq=valid_freq)
    seconds = time.perf_counter() - started
    losses = np.asarray(model.trainer.training_logs["loss"])
    if len(losses) != num_iterations or not np.all(np.isfinite(losses)):
        raise ValueError(f"Training failed: {len(losses)} of {num_iterations} losses, finite {np.isfinite(losses).all()}.")
    if not model.solver.is_trained:
        raise ValueError("The solver is not marked as trained.")
    return losses, seconds


def loss_summary(losses, window=25):
    """Mean loss over the first and the last ``window`` iterations, as text."""
    return f"mean loss first {window} {losses[:window].mean():.5f}, last {window} {losses[-window:].mean():.5f}"
