"""State, observations, and transition rules for the three delivery grids."""

from dataclasses import dataclass
from itertools import combinations, permutations, product
import random

import numpy as np

from .config import CoordinationConfig, OpenGridConfig

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))
ACTION_COUNT = len(MOVES)
Cell = tuple[int, int]


@dataclass(frozen=True)
class OpenState:
    """Hold the immutable snapshot used by OpenGrid transitions, trainers, and replay."""

    positions: tuple[Cell, ...]
    ground: tuple[Cell | None, ...]
    carrying: tuple[bool, ...]
    time: int = 0
    layout_seed: int = 0


class OpenGrid:
    """Model the grid used by training, evaluation, and checkpoint replay."""

    def __init__(self, config: OpenGridConfig):
        """Build the depot and legal spawn cells for OpenGrid.reset."""
        self.config = config
        center = config.grid_size // 2
        self.depot = (center, center)
        self.cells = [
            cell for cell in product(range(config.grid_size), repeat=2)
            if cell != self.depot
        ]

    ends_on_delivery = False

    def active(self, state: OpenState) -> bool:
        """Return whether work remains for episode behavior metrics."""
        return any(state.carrying) or any(cell is not None for cell in state.ground)

    def team_reward(self, state: OpenState, successor: OpenState, deliveries: int) -> float:
        """Expose the one-step reward through the common trainer interface."""
        return self.reward(successor, deliveries)

    def delivery_agents(self, state: OpenState, successor: OpenState) -> list[int]:
        """Identify the drones that reached the depot while carrying a parcel."""
        return [i + 1 for i, loaded in enumerate(state.carrying)
                if loaded and successor.positions[i] == self.depot]

    def reset(self, seed: int) -> OpenState:
        """Sample a reproducible starting layout for Trainer.episode and replay."""
        count = self.config.drones
        cells = random.Random(seed).sample(self.cells, count + self.config.parcels)
        return OpenState(tuple(cells[:count]), tuple(cells[count:]), (False,) * count, layout_seed=seed)

    def legal(self, state: OpenState) -> np.ndarray:
        """Return the boundary masks consumed by the policy and reward queries."""
        size = self.config.grid_size
        return np.array([
            [0 <= row + dy < size and 0 <= col + dx < size for dy, dx in MOVES]
            for row, col in state.positions
        ], dtype=bool)

    def step(self, state: OpenState, actions: tuple[int, ...]) -> tuple[OpenState, int]:
        """Resolve a joint action for training, counterfactual queries, and replay."""
        if state.time >= self.config.horizon:
            raise ValueError("Cannot step after the episode horizon")
        if len(actions) != self.config.drones:
            raise ValueError("Expected one action per drone")
        positions = []
        size = self.config.grid_size
        for (row, col), action in zip(state.positions, actions):
            if not 0 <= action < ACTION_COUNT:
                raise ValueError(f"Unknown action {action}")
            dy, dx = MOVES[action]
            new_cell = (row + dy, col + dx)
            if not all(0 <= coordinate < size for coordinate in new_cell):
                raise ValueError(f"Illegal move from {(row, col)}")
            positions.append(new_cell)

        ground = list(state.ground)
        carrying = list(state.carrying)
        deliveries = 0
        for i, position in enumerate(positions):
            if carrying[i] and position == self.depot:
                deliveries += 1
                carrying[i] = False
            elif not carrying[i] and position in ground:
                ground[ground.index(position)] = None
                carrying[i] = True
        if deliveries and self.config.respawn_parcels:
            occupied = set(positions) | set(ground)
            available = [cell for cell in self.cells if cell not in occupied]
            # Key the draw to the episode and turn so counterfactual queries cannot advance it.
            rng = random.Random(f"{state.layout_seed}:{state.time}")
            for cell in rng.sample(available, deliveries):
                ground[ground.index(None)] = cell
        successor = OpenState(tuple(positions), tuple(ground), tuple(carrying),
                          state.time + 1, state.layout_seed)
        return successor, deliveries

    def reward(self, successor: OpenState, deliveries: int) -> float:
        """Compute team reward for actual and counterfactual transitions."""
        unfinished = any(successor.carrying) or any(cell is not None for cell in successor.ground)
        return deliveries * self.config.delivery_reward - self.config.step_penalty * unfinished

    def training_reward(self, state: OpenState, successor: OpenState, deliveries: int,
                        previous_potential: float) -> float:
        """Score sampled and counterfactual transitions for all three trainers."""
        cfg = self.config
        bonus = self.shaping_bonus(previous_potential, successor)
        if cfg.reward_mode == "standard":
            return self.reward(successor, deliveries) + bonus

        reward = deliveries * cfg.dropoff_credit + bonus
        parcels = tuple(cell for cell in state.ground if cell is not None)
        for i, (row, col) in enumerate(state.positions):
            loaded = state.carrying[i]
            if successor.carrying[i] and not loaded:
                reward += cfg.pickup_credit
            targets = (self.depot,) if loaded else parcels
            if targets:
                y, x = successor.positions[i]
                before = min(abs(row - r) + abs(col - c) for r, c in targets)
                after = min(abs(y - r) + abs(x - c) for r, c in targets)
                reward += cfg.progress_credit if after < before else -cfg.nonprogress_cost
        collisions = sum(a == b for a, b in combinations(successor.positions, 2))
        return reward - cfg.collision_cost * collisions

    def potential(self, state: OpenState) -> float:
        """Return negative mean target distance for the trainer's shaping reward."""
        if state.time >= self.config.horizon:
            return 0.0
        parcels = tuple(cell for cell in state.ground if cell is not None)
        total = 0
        for (row, col), loaded in zip(state.positions, state.carrying):
            targets = (self.depot,) if loaded else parcels
            total += min((abs(y - row) + abs(x - col) for y, x in targets), default=0)
        return -total / len(state.positions)

    def shaping_bonus(self, previous_potential: float, successor: OpenState) -> float:
        """Return the discounted potential change for a real or counterfactual successor."""
        if not self.config.shaping_weight:
            return 0.0
        return self.config.shaping_weight * (
            self.config.gamma * self.potential(successor) - previous_potential
        )

    def features(self, state: OpenState) -> tuple[np.ndarray, np.ndarray]:
        """Encode per-drone observations and global critic inputs for the policy rollout."""
        scale = self.config.grid_size - 1
        positions = np.asarray(state.positions, dtype=np.float32) / scale
        drone_features = np.column_stack((positions, state.carrying))
        parcels = [
            (-1.0, -1.0) if cell is None else tuple(x / scale for x in cell)
            for cell in state.ground
        ]
        common = [x for cell in parcels for x in cell]
        common.extend(x / scale for x in self.depot)
        common.append((self.config.horizon - state.time) / self.config.horizon)
        if self.config.relative_observations:
            observations = [self.agent_observation(state, i) for i in range(len(positions))]
        else:
            observations = [[*drone, *common] for drone in drone_features]
        global_state = [*drone_features.ravel(), *common]
        return np.asarray(observations, dtype=np.float32), np.asarray(global_state, dtype=np.float32)

    def agent_observation(self, state: OpenState, i: int) -> list[float]:
        """Encode visible geometry from drone i's perspective for OpenGrid.features."""
        row, col = state.positions[i]
        scale = self.config.grid_size - 1
        observation = [
            row / scale, col / scale, float(state.carrying[i]),
            (self.depot[0] - row) / scale, (self.depot[1] - col) / scale,
            1 - state.time / self.config.horizon,
        ]
        offsets = [
            (cell[0] - row, cell[1] - col) for cell in state.ground if cell is not None
        ]
        # Present the nearest parcel first, breaking equal distances by offset.
        offsets.sort(key=lambda offset: (abs(offset[0]) + abs(offset[1]), offset))
        for dy, dx in offsets:
            observation.extend((dy / scale, dx / scale, 1.0))
        observation.extend([0.0] * (3 * (self.config.parcels - len(offsets))))
        for j, (other_row, other_col) in enumerate(state.positions):
            if j != i:
                observation.extend(((other_row - row) / scale, (other_col - col) / scale,
                                    float(state.carrying[j])))
        return observation


@dataclass(frozen=True)
class CoordinationState:
    """Hold the immutable snapshot used by MixedGrid transitions, trainers, and replay."""

    positions: tuple[Cell, ...]
    ground: tuple[Cell | None, ...]
    carrying: tuple[bool, ...]
    time: int = 0
    layout_seed: int = 0
    heavy: Cell | None = None
    carriers: tuple[int, ...] = ()
    delivered_by: tuple[int, ...] = ()
    heavy_delivered: bool = False
    invalid_carry: bool = False
    previous_moves: tuple[Cell, ...] = ()


class MixedGrid:
    """Model the grid used by training, evaluation, and checkpoint replay."""

    def __init__(self, config: CoordinationConfig):
        """Build the depot and legal spawn cells for MixedGrid.reset."""
        self.config = config
        center = config.grid_size // 2
        self.depot = (center, center)
        self.cells = [
            cell for cell in product(range(config.grid_size), repeat=2)
            if cell != self.depot
        ]

    ends_on_delivery = True

    def team_reward(self, state: CoordinationState, successor: CoordinationState,
                    deliveries: int) -> float:
        """Expose the one-step reward through the common trainer interface."""
        return self.reward(state, successor, deliveries)

    def delivery_agents(self, state: CoordinationState, successor: CoordinationState) -> tuple[int, ...]:
        """Return the credited delivery drones from the completed transition."""
        return successor.delivered_by

    def reset(self, seed: int) -> CoordinationState:
        """Sample a reproducible starting layout for Trainer.episode and replay."""
        rng = random.Random(seed)
        center = self.depot[0]
        interior = [cell for cell in self.cells
                    if all(0 < coordinate < self.config.grid_size - 1 for coordinate in cell)]
        heavy = rng.choice([cell for cell in interior if center in cell])
        choices = [cell for cell in interior if cell != heavy]
        light = rng.choice(choices)
        positions = rng.sample([cell for cell in self.cells if cell not in (light, heavy)], 3)
        return CoordinationState(tuple(positions), (light,), (False,) * 3, layout_seed=seed, heavy=heavy)

    def carry_slots(self, heavy: Cell) -> tuple[Cell, Cell]:
        """Return opposite carrier positions perpendicular to the route to the depot."""
        row, col = heavy
        if row == self.depot[0]:
            return (row - 1, col), (row + 1, col)
        return (row, col - 1), (row, col + 1)

    def legal(self, state: CoordinationState) -> np.ndarray:
        """Return the boundary masks consumed by the policy and reward queries."""
        if not self.active(state):
            masks = np.zeros((len(state.positions), ACTION_COUNT), dtype=bool)
            masks[:, -1] = True
            return masks
        size = self.config.grid_size
        return np.array([
            [0 <= row + dy < size and 0 <= col + dx < size for dy, dx in MOVES]
            for row, col in state.positions
        ], dtype=bool)

    def step(self, state: CoordinationState, actions: tuple[int, ...]) -> tuple[CoordinationState, int]:
        """Resolve a joint action for training, counterfactual queries, and replay."""
        if state.time >= self.config.horizon:
            raise ValueError("Cannot step after the episode horizon")
        if len(actions) != self.config.drones:
            raise ValueError("Expected one action per drone")
        positions = []
        size = self.config.grid_size
        for (row, col), action in zip(state.positions, actions):
            if not 0 <= action < ACTION_COUNT:
                raise ValueError(f"Unknown action {action}")
            dy, dx = MOVES[action]
            new_cell = (row + dy, col + dx)
            if not all(0 <= coordinate < size for coordinate in new_cell):
                raise ValueError(f"Illegal move from {(row, col)}")
            positions.append(new_cell)

        heavy = state.heavy
        carriers = state.carriers
        invalid = False
        heavy_delivered = False
        delivered_by = []
        occupied_carriers = carriers
        if carriers:
            first, second = carriers
            dy, dx = MOVES[actions[first]]
            candidate = (heavy[0] + dy, heavy[1] + dx)
            toward = (
                abs(candidate[0] - self.depot[0]) + abs(candidate[1] - self.depot[1])
                < abs(heavy[0] - self.depot[0]) + abs(heavy[1] - self.depot[1])
            )
            if actions[first] == actions[second] and toward:
                heavy = candidate
                if heavy == self.depot:
                    heavy = None
                    carriers = ()
                    heavy_delivered = True
                    delivered_by.append(first + 1)
            elif (dy, dx) != (0, 0) or actions[first] != actions[second]:
                invalid = True
                for index in carriers:
                    positions[index] = state.positions[index]

        ground = list(state.ground)
        carrying = list(state.carrying)
        for i, position in enumerate(positions):
            if i in occupied_carriers:
                continue
            if carrying[i] and position == self.depot:
                delivered_by.append(i + 1)
                carrying[i] = False
            elif not carrying[i] and position in ground:
                ground[ground.index(position)] = None
                carrying[i] = True
        if heavy is not None and not carriers:
            slots = self.carry_slots(heavy)
            eligible = {position: i for i, position in reversed(list(enumerate(positions)))
                        if not carrying[i]}
            if all(slot in eligible for slot in slots):
                carriers = tuple(eligible[slot] for slot in slots)
        moves = tuple((y - row, x - col)
                      for (row, col), (y, x) in zip(state.positions, positions))
        successor = CoordinationState(tuple(positions), tuple(ground), tuple(carrying),
                          state.time + 1, state.layout_seed, heavy, carriers,
                          tuple(delivered_by), heavy_delivered, invalid, moves)
        return successor, len(delivered_by)

    def active(self, state: CoordinationState) -> bool:
        """Return whether either parcel is still waiting or in transit."""
        return state.heavy is not None or any(state.carrying) or any(state.ground)

    def reward(self, state: CoordinationState, successor: CoordinationState, deliveries: int) -> float:
        """Score pickup, delivery, elapsed time and formation violations for the team."""
        pickups = sum(new and not old for old, new in zip(state.carrying, successor.carrying))
        pickups += 2 * bool(successor.carriers and not state.carriers)
        reversals = sum(
            old != (0, 0) and new == (-old[0], -old[1])
            for old, new in zip(state.previous_moves, successor.previous_moves)
        )
        return (self.config.pickup_credit * pickups
                + self.config.delivery_reward * (deliveries + successor.heavy_delivered)
                - self.config.step_penalty * self.active(state)
                - self.config.formation_cost * successor.invalid_carry
                - self.config.reversal_cost * reversals)

    def training_reward(self, state: CoordinationState, successor: CoordinationState, deliveries: int,
                        previous_potential: float) -> float:
        """Apply the same team reward to sampled and counterfactual actions."""
        return self.reward(state, successor, deliveries) + self.shaping_bonus(previous_potential, successor)

    def potential(self, state: CoordinationState) -> float:
        """Return negative mean target distance for the trainer's shaping reward."""
        if state.time >= self.config.horizon or not self.active(state):
            return 0.0
        parcels = tuple(cell for cell in state.ground if cell is not None)
        total = 0
        for (row, col), loaded in zip(state.positions, state.carrying):
            targets = (self.depot,) if loaded else parcels
            total += min((abs(y - row) + abs(x - col) for y, x in targets), default=0)
        if state.heavy is not None:
            row, col = state.heavy
            total += 2 * (abs(row - self.depot[0]) + abs(col - self.depot[1]))
            if not state.carriers:
                first, second = self.carry_slots(state.heavy)
                total += min(
                    abs(a[0] - first[0]) + abs(a[1] - first[1])
                    + abs(b[0] - second[0]) + abs(b[1] - second[1])
                    for a, b in permutations(state.positions, 2)
                )
        return -total / len(state.positions)

    def shaping_bonus(self, previous_potential: float, successor: CoordinationState) -> float:
        """Return the discounted potential change for a real or counterfactual successor."""
        if not self.config.shaping_weight:
            return 0.0
        return self.config.shaping_weight * (
            self.config.gamma * self.potential(successor) - previous_potential
        )

    def features(self, state: CoordinationState) -> tuple[np.ndarray, np.ndarray]:
        """Encode per-drone observations and global critic inputs for the policy rollout."""
        scale = self.config.grid_size - 1
        positions = np.asarray(state.positions, dtype=np.float32) / scale
        drone_features = np.column_stack((positions, state.carrying))
        parcels = [
            (-1.0, -1.0) if cell is None else tuple(x / scale for x in cell)
            for cell in state.ground
        ]
        common = [x for cell in parcels for x in cell]
        common.extend(x / scale for x in self.depot)
        common.append((self.config.horizon - state.time) / self.config.horizon)
        if self.config.relative_observations:
            observations = [self.agent_observation(state, i) for i in range(len(positions))]
        else:
            observations = [[*drone, *common] for drone in drone_features]
        heavy = state.heavy
        global_state = [*drone_features.ravel(), *common,
                        *(coordinate / scale for coordinate in (heavy or (-1, -1))),
                        *(float(i in state.carriers) for i in range(len(positions)))]
        moves = state.previous_moves or ((0, 0),) * len(positions)
        global_state.extend(coordinate for move in moves for coordinate in move)
        for i, observation in enumerate(observations):
            row, col = state.positions[i]
            observation.extend(((heavy[0] - row) / scale, (heavy[1] - col) / scale, 1.0)
                               if heavy is not None else (0.0, 0.0, 0.0))
            observation.extend(float((i + offset) % len(positions) in state.carriers)
                               for offset in range(len(positions)))
            observation.extend(coordinate for offset in range(len(positions))
                               for coordinate in moves[(i + offset) % len(positions)])
        return np.asarray(observations, dtype=np.float32), np.asarray(global_state, dtype=np.float32)

    def agent_observation(self, state: CoordinationState, i: int) -> list[float]:
        """Encode visible geometry from drone i's perspective for MixedGrid.features."""
        row, col = state.positions[i]
        scale = self.config.grid_size - 1
        observation = [
            row / scale, col / scale, float(state.carrying[i]),
            (self.depot[0] - row) / scale, (self.depot[1] - col) / scale,
            1 - state.time / self.config.horizon,
        ]
        offsets = [
            (cell[0] - row, cell[1] - col) for cell in state.ground if cell is not None
        ]
        # Present the nearest parcel first, breaking equal distances by offset.
        offsets.sort(key=lambda offset: (abs(offset[0]) + abs(offset[1]), offset))
        for dy, dx in offsets:
            observation.extend((dy / scale, dx / scale, 1.0))
        observation.extend([0.0] * (3 * (len(state.ground) - len(offsets))))
        for j, (other_row, other_col) in enumerate(state.positions):
            if j != i:
                observation.extend(((other_row - row) / scale, (other_col - col) / scale,
                                    float(state.carrying[j])))
        return observation


class EscortGrid(MixedGrid):
    """Carry one parcel with a designated carrier and two adjacent escorts."""

    def reset(self, seed: int) -> CoordinationState:
        """Sample a reproducible starting layout for Trainer.episode and replay."""
        rng = random.Random(seed)
        heavy = rng.choice([cell for cell in self.cells
                            if all(0 < x < self.config.grid_size - 1 for x in cell)])
        nearby = [cell for cell in self.cells
                  if 1 <= self.distance(cell, heavy) <= 2]
        positions = rng.sample(nearby, 3)
        return CoordinationState(tuple(positions), (), (False,) * 3, layout_seed=seed, heavy=heavy)

    @staticmethod
    def distance(first: Cell, second: Cell) -> int:
        """Return Manhattan distance between cells."""
        return abs(first[0] - second[0]) + abs(first[1] - second[1])

    def step(self, state: CoordinationState, actions: tuple[int, ...]) -> tuple[CoordinationState, int]:
        """Resolve a joint action for training, counterfactual queries, and replay."""
        if state.time >= self.config.horizon or not self.active(state):
            raise ValueError("Cannot step after the episode ends")
        if len(actions) != self.config.drones:
            raise ValueError("Expected one action per drone")
        positions = []
        size = self.config.grid_size
        for (row, col), action in zip(state.positions, actions):
            if not 0 <= action < ACTION_COUNT:
                raise ValueError(f"Unknown action {action}")
            dy, dx = MOVES[action]
            new_cell = (row + dy, col + dx)
            if not all(0 <= coordinate < size for coordinate in new_cell):
                raise ValueError(f"Illegal move from {(row, col)}")
            positions.append(new_cell)

        heavy = state.heavy
        carriers = state.carriers
        invalid = False
        heavy_delivered = False
        delivered_by = []
        if carriers:
            carrier, = carriers
            candidate = positions[carrier]
            escorts = [i for i in range(len(positions)) if i != carrier]
            escort_cells = [positions[i] for i in escorts]
            blocked = any(candidate == state.positions[i] for i in escorts)
            surrounded = (len(set(escort_cells)) == len(escorts)
                          and all(self.distance(candidate, cell) == 1 for cell in escort_cells))
            if blocked or not surrounded:
                invalid = True
                positions = list(state.positions)
            else:
                heavy = candidate
                if heavy == self.depot:
                    heavy = None
                    carriers = ()
                    heavy_delivered = True
                    delivered_by.append(carrier + 1)
        else:
            # Drones assemble around the parcel before one takes the center cell.
            positions = [old if new == heavy else new
                         for old, new in zip(state.positions, positions)]
            if len(set(positions)) == len(positions) and all(
                self.distance(position, heavy) == 1 for position in positions
            ):
                carrier = min(range(len(positions)),
                              key=lambda i: (self.distance(positions[i], self.depot), i))
                carriers = (carrier,)
                positions[carrier] = heavy

        moves = tuple((y - row, x - col)
                      for (row, col), (y, x) in zip(state.positions, positions))
        successor = CoordinationState(tuple(positions), (), state.carrying,
                          state.time + 1, state.layout_seed, heavy, carriers,
                          tuple(delivered_by), heavy_delivered, invalid, moves)
        return successor, len(delivered_by)

    def active(self, state: CoordinationState) -> bool:
        """Return whether the single parcel is still waiting or in transit."""
        return state.heavy is not None

    def potential(self, state: CoordinationState) -> float:
        """Return negative mean target distance for the trainer's shaping reward."""
        if state.time >= self.config.horizon or not self.active(state):
            return 0.0
        heavy = state.heavy
        total = 2 * self.distance(heavy, self.depot)
        if not state.carriers:
            neighbors = [(heavy[0] + dy, heavy[1] + dx) for dy, dx in MOVES[:-1]]
            total += min(sum(self.distance(drone, slot) for drone, slot in zip(state.positions, slots))
                         for group in combinations(neighbors, 3)
                         for slots in permutations(group))
        return -total / len(state.positions)
