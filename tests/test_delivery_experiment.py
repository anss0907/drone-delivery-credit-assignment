from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from drone_delivery.config import OPEN_DEFAULT as DEFAULT
from drone_delivery.environments import OpenGrid as Grid, OpenState as State
from drone_delivery.training import Trainer, next_step, policy_average, returns


def test_grid_pickup_tie_and_counterfactual_dropoff():
    """Check deterministic fixtures, legal masks, pickup priority, and delivery credit."""
    grid = Grid(DEFAULT)
    reset = grid.reset(8)
    assert reset == grid.reset(8)
    assert len(set(reset.positions + reset.ground)) == 6
    state = State(((0, 0), (0, 2), (3, 2)), ((0, 1), None, None), (False, False, True))
    assert grid.legal(state)[0].tolist() == [False, True, False, True, True]
    actual, delivered = grid.step(state, (3, 2, 3))
    _, alternative = grid.step(state, (3, 2, 4))
    assert (delivered, alternative) == (1, 0)
    assert state.ground == ((0, 1), None, None)
    assert actual.carrying == (True, False, False)


def test_event_reward_for_pickup_dropoff_collision_and_alternative():
    """Check both scores for a pickup tie with an independent depot delivery."""
    grid = Grid(replace(DEFAULT, reward_mode="events"))
    state = State(((0, 0), (0, 2), (3, 2)), ((0, 1), None, None), (False, False, True))
    successor, count = grid.step(state, (3, 2, 3))
    # One successful pickup, one drop-off, three closer moves, one colliding pair.
    assert grid.training_reward(state, successor, count, 0) == pytest.approx((7 + 7 + 1.5 - 1) / 7)
    alternative, count = grid.step(state, (3, 4, 3))
    # The second drone stays. Its teammate's pickup does not change its old target.
    assert grid.training_reward(state, alternative, count, 0) == pytest.approx((7 + 7 + 1 - 1) / 7)
    idle, count = grid.step(state, (4, 4, 4))
    assert grid.training_reward(state, idle, count, 0) == pytest.approx((-3) / 7)


def test_distance_shaping_and_terminal_potential():
    """Check progress toward both targets and the fixed-horizon potential boundary."""
    cfg = replace(DEFAULT, shaping_weight=0.05)
    grid = Grid(cfg)
    state = State(((0, 0), (3, 0), (5, 5)), ((0, 2), None, None), (False, True, False))
    progress, _ = grid.step(state, (3, 3, 4))
    idle, _ = grid.step(state, (4, 4, 4))
    assert grid.potential(state) == pytest.approx(-13 / 3)
    assert grid.potential(progress) == pytest.approx(-11 / 3)
    assert grid.shaping_bonus(grid.potential(state), progress) > grid.shaping_bonus(
        grid.potential(state), idle
    )
    terminal = replace(progress, time=cfg.horizon)
    assert grid.potential(terminal) == 0
    discounted_bonus = grid.shaping_bonus(grid.potential(state), progress) + (
        cfg.gamma * grid.shaping_bonus(grid.potential(progress), terminal)
    )
    assert discounted_bonus == pytest.approx(-cfg.shaping_weight * grid.potential(state))


def test_target_and_policy_average():
    """Check shared return and baseline helpers against hand-computed values."""
    rewards = torch.tensor([[1., 2.]])
    bootstrap = next_step(torch.tensor([[3., 4.]]))
    torch.testing.assert_close(returns(rewards, bootstrap, 0.5, 0.5),
                               torch.tensor([[2.5, 2.]]))
    torch.testing.assert_close(policy_average(torch.tensor([0.25, 0.75, 0.0]),
                                              torch.tensor([1., 3., 99.])), torch.tensor(2.5))


@pytest.mark.parametrize("method", ["shared", "difference"])
def test_on_policy_update(method):
    """Check that each trainer updates the actor and reports finite losses."""
    cfg = replace(DEFAULT, horizon=8, episodes_per_batch=2, batches=1,
                  evaluate_every=1, evaluation_seeds=(10000, 10001))
    trainer = Trainer(method, cfg, 0, Grid)
    initial = [p.detach().clone() for p in trainer.actor.parameters()]
    first, last = list(trainer.metrics())
    assert last["training_steps"] == 16
    assert last["eval_deliveries"] is not None
    assert math.isfinite(last["actor_loss"])
    assert any(not torch.equal(before, after) for before, after in zip(initial, trainer.actor.parameters()))
    if method == "difference":
        assert last["simulator_queries"] > 0
        assert last["critic_loss"] is None
    else:
        assert last["simulator_queries"] == 0
        assert math.isfinite(last["critic_loss"])
    assert first["training_steps"] == 0


def test_step_cost_stops_when_all_parcels_are_delivered():
    """Check that waiting costs reward and completing the last delivery removes the cost."""
    grid = Grid(replace(DEFAULT, respawn_parcels=False))
    state = State(((3, 2), (0, 0), (0, 1)), (None, None, None), (True, False, False))
    waiting, wait_count = grid.step(state, (4, 4, 4))
    finished, delivery_count = grid.step(state, (3, 4, 4))
    after_finish, later_count = grid.step(finished, (4, 4, 4))
    assert grid.reward(waiting, wait_count) == -DEFAULT.step_penalty
    assert grid.reward(finished, delivery_count) == DEFAULT.delivery_reward
    assert grid.reward(after_finish, later_count) == 0


def test_simultaneous_deliveries_spawn_distinct_parcels():
    """Check the parcel total and deterministic counterfactual transitions after two deliveries."""
    grid = Grid(DEFAULT)
    state = State(((3, 2), (2, 3), (0, 0)), ((5, 5), None, None),
                  (True, True, False), layout_seed=55)
    successor, deliveries = grid.step(state, (3, 1, 4))
    grid.step(state, (4, 1, 4))
    assert grid.step(state, (3, 1, 4)) == (successor, deliveries)
    assert deliveries == 2
    assert len(set(successor.ground)) == 3
    assert not set(successor.ground).intersection(successor.positions)
    assert grid.reward(successor, deliveries) == 2 * DEFAULT.delivery_reward - DEFAULT.step_penalty


def test_relative_observations_show_parcels_and_teammates():
    """Check the geometry and masks seen by the shared actor and the legacy replay shape."""
    state = State(((1, 1), (4, 1), (1, 3)), ((5, 5), None, (1, 2)), (False, True, False))
    obs, critic = Grid(DEFAULT).features(state)
    assert obs.shape == (3, 21)
    assert obs[0].tolist() == pytest.approx([
        .2, .2, 0, .4, .4, 1, 0, .2, 1, .8, .8, 1, 0, 0, 0, .6, 0, 1, 0, .4, 0
    ])
    old_obs, old_critic = Grid(replace(DEFAULT, relative_observations=False)).features(state)
    assert old_obs.shape == (3, 12)
    assert (critic == old_critic).all()


def test_reverse_time_fits_each_step_before_actor_credit():
    """Verify optimizer step count and actor weights computed from the fitted critic."""
    cfg = replace(DEFAULT, horizon=4, critic_schedule="reverse-time")
    trainer = Trainer("shared", cfg, 0, Grid)
    episode = trainer.episode(17, True)
    states = torch.from_numpy(np.stack(episode.states))[None]
    diagnostics = trainer.update([episode], 1)
    parameter = next(trainer.critic.parameters())
    assert trainer.critic_opt.state[parameter]["step"].item() == cfg.horizon
    with torch.no_grad():
        values = trainer.critic(states).squeeze(-1)
        weights = torch.tensor([episode.rewards]) + cfg.gamma * next_step(values) - values
    assert diagnostics["actor_weight_rms"] == pytest.approx(weights.square().mean().sqrt().item())
