from dataclasses import replace

import pytest

from drone_delivery.config import MIXED_DEFAULT as DEFAULT
from drone_delivery.environments import MixedGrid as Grid, CoordinationState as State


def test_heavy_pickup_failed_carry_and_delivery():
    """Exercise both counterfactual carry moves from the same attached state."""
    grid = Grid(DEFAULT)
    start = State(((2, 5), (4, 5), (0, 0)), ((1, 1),), (False,) * 3, heavy=(3, 4))
    attached, count = grid.step(start, (2, 2, 4))
    assert count == 0
    assert attached.carriers == (0, 1)
    assert grid.reward(start, attached, count) == pytest.approx(1.98)
    rejected, count = grid.step(attached, (2, 4, 4))
    assert count == 0 and rejected.invalid_carry
    assert rejected.positions == attached.positions
    assert rejected.carriers == attached.carriers
    delivered, count = grid.step(attached, (2, 2, 4))
    assert count == 1 and delivered.heavy_delivered
    assert delivered.heavy is None and delivered.carriers == ()
    assert grid.reward(attached, delivered, count) == pytest.approx(1.98)


def test_light_delivery_ends_active_play():
    """Verify light credit and forced idle padding after the final delivery."""
    grid = Grid(DEFAULT)
    start = State(((3, 2), (1, 0), (0, 0)), (None,), (True, False, False))
    delivered, count = grid.step(start, (3, 4, 4))
    assert count == 1 and delivered.delivered_by == (1,)
    assert grid.reward(start, delivered, count) == pytest.approx(0.98)
    assert not grid.active(delivered)
    assert grid.legal(delivered).tolist() == [[False] * 4 + [True]] * 3


def test_seeded_heavy_routes_are_reachable():
    """Follow every sampled carry lane to the depot with matched actions."""
    grid = Grid(DEFAULT)
    for seed in range(30):
        start = grid.reset(seed)
        heavy = start.heavy
        attached = replace(start, positions=(*grid.carry_slots(heavy), (0, 0)), carriers=(0, 1))
        while attached.heavy is not None:
            row, col = attached.heavy
            action = 1 if row < 3 else 0 if row > 3 else 3 if col < 3 else 2
            assert grid.legal(attached)[:2, action].all()
            attached, _ = grid.step(attached, (action, action, 4))
        assert attached.heavy_delivered
