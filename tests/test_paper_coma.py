"""Exercise the submitted COMA implementation on every supported task."""

from dataclasses import replace
import math

import pytest

from drone_delivery.__main__ import MODES
from drone_delivery.training import PAPER_SETTINGS, PaperCOMATrainer, RecurrentActor


@pytest.mark.parametrize("mode", MODES)
def test_paper_critic_updates_before_actor(mode):
    """Run one recurrent update and check the critic's per-timestep schedule."""
    grid_type, defaults = MODES[mode]
    config = replace(defaults, horizon=4, episodes_per_batch=2, **PAPER_SETTINGS)
    trainer = PaperCOMATrainer("coma", config, 0, grid_type)
    rollouts = [trainer.episode(seed, True) for seed in (1, 2)]
    diagnostics = trainer.update(rollouts, 1)
    assert isinstance(trainer.actor, RecurrentActor)
    assert trainer.critic_updates == max(len(episode.actions) for episode in rollouts)
    assert all(math.isfinite(value) for value in diagnostics.values())
