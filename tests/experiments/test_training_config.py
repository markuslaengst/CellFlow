import optax
import pytest

from cellflow.experiments import TrainingConfig
from cellflow.experiments._variants import make_optimizer


def test_gradient_accumulation_wraps_the_optimizer():
    assert isinstance(make_optimizer(TrainingConfig(learning_rate=5e-5, gradient_accumulation_steps=20)), optax.MultiSteps)
    assert not isinstance(make_optimizer(TrainingConfig()), optax.MultiSteps)
    with pytest.raises(ValueError, match="at least 1"):
        TrainingConfig(gradient_accumulation_steps=0)
