"""Configuration defaults for the open grid and coordination tasks."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class OpenGridConfig:
    """Store experiment settings consumed by Grid, Trainer, and the CLIs."""

    grid_size: int = 6  # Fixed by the assignment. Larger/smaller grids lengthen/shorten routes.
    drones: int = 3  # Fixed by the assignment. More/fewer drones raise/lower joint coordination demands.
    parcels: int = 3  # More/fewer parcels increase/decrease the concurrent workload and evaluation quota.
    respawn_parcels: bool = True  # True replaces each delivery. False uses a finite set of parcels.
    relative_observations: bool = True  # Use ego-relative geometry and teammate loads. False replays older local observations.
    horizon: int = 60  # Higher gives more time to deliver and raises rollout cost. Lower cuts both.
    delivery_reward: float = 1.0  # Higher makes delivery more valuable relative to waiting cost. Lower does the reverse.
    step_penalty: float = 0.02  # Positive cost subtracted while work remains. With respawns and a fixed horizon this shifts every episode return equally.
    shaping_weight: float = 0.0  # Higher gives distance progress more weight during training. Zero uses only the original reward.
    reward_mode: str = "standard"  # Select "events" for pickup, delivery, movement and collision training credits.
    pickup_credit: float = 1.0  # Higher puts more emphasis on collecting parcels, lower on completing the route.
    dropoff_credit: float = 1.0  # Higher favors completed deliveries more strongly, lower weakens that incentive.
    progress_credit: float = 0.5 / 7  # Higher favors moves toward a target more strongly, lower reduces that bias.
    nonprogress_cost: float = 1 / 7  # Higher discourages waiting or detours more strongly, lower makes them cheaper.
    collision_cost: float = 1 / 7  # Higher discourages sharing a cell more strongly, lower tolerates congestion.
    gamma: float = 0.97  # Higher values give distant rewards more weight. Lower values favor near-term rewards.
    td_lambda: float = 0.8  # Higher relies on longer sampled returns. Lower relies more on bootstrapped critic values.
    hidden_size: int = 64  # Larger networks can represent more but cost more. Smaller networks trade capacity for speed.
    actor_lr: float = 0.001  # Higher makes larger policy updates, which can destabilize training. Lower adapts more slowly.
    critic_lr: float = 0.002  # Higher adapts values faster but can overshoot. Lower makes smaller value updates.
    entropy_weight: float = 0.01  # Higher encourages more exploration. Lower lets policy probabilities concentrate sooner.
    critic_schedule: str = "batch"  # batch reproduces the five-seed runs. reverse-time fits each timestep before actor credit.
    target_sync_batches: int = 5  # Higher keeps critic targets fixed longer. Lower makes targets track the critic more closely.
    episodes_per_batch: int = 16  # Higher averages more samples per update. Lower gives more frequent updates per environment step.
    batches: int = 10000  # Higher/lower increases/decreases the number of updates and total training steps.
    evaluate_every: int = 20  # Higher runs evaluations less often. Lower gives a denser curve at a higher evaluation cost.
    train_seed: int = 0  # Changing this changes initialization, layouts, and action draws. Seed values have no ordered effect.
    evaluation_seeds: tuple[int, ...] = tuple(range(10000, 10080))  # More/fewer seeds reduce/increase sampling noise and cost more/less.
    torch_threads: int = 1  # More threads can help larger models but add overhead here. Fewer use less CPU concurrency.


@dataclass(frozen=True)
class CoordinationConfig:
    """Store experiment settings consumed by Grid, Trainer, and the CLIs."""

    grid_size: int = 6  # Fixed by the assignment. Larger/smaller grids lengthen/shorten routes.
    drones: int = 3  # Fixed by the assignment. More/fewer drones raise/lower joint coordination demands.
    parcels: int = 2  # More/fewer parcels increase/decrease the concurrent workload and evaluation quota.
    relative_observations: bool = True  # Use ego-relative geometry and teammate loads. False replays older local observations.
    horizon: int = 40  # Higher gives more time to deliver and raises rollout cost. Lower cuts both.
    delivery_reward: float = 1.0  # Higher makes delivery more valuable relative to waiting cost. Lower does the reverse.
    step_penalty: float = 0.02  # Positive cost subtracted while work remains. The cost stops after both deliveries.
    shaping_weight: float = 0.05  # Higher gives distance progress more weight during training. Zero uses only the original reward.
    pickup_credit: float = 1.0  # Higher puts more emphasis on collecting parcels, lower on completing the route.
    reversal_cost: float = 0.01  # Team cost per drone that immediately reverses its actual move.
    formation_cost: float = 0.1  # Higher penalizes a broken carry attempt more heavily.
    gamma: float = 0.97  # Higher values give distant rewards more weight. Lower values favor near-term rewards.
    td_lambda: float = 0.8  # Higher relies on longer sampled returns. Lower relies more on bootstrapped critic values.
    hidden_size: int = 64  # Larger networks can represent more but cost more. Smaller networks trade capacity for speed.
    actor_lr: float = 0.001  # Higher makes larger policy updates, which can destabilize training. Lower adapts more slowly.
    critic_lr: float = 0.002  # Higher adapts values faster but can overshoot. Lower makes smaller value updates.
    entropy_weight: float = 0.01  # Higher encourages more exploration. Lower lets policy probabilities concentrate sooner.
    critic_schedule: str = "batch"  # batch reproduces the five-seed runs. reverse-time fits each timestep before actor credit.
    target_sync_batches: int = 5  # Higher keeps critic targets fixed longer. Lower makes targets track the critic more closely.
    episodes_per_batch: int = 8  # Higher averages more samples per update. Lower gives more frequent updates per environment step.
    batches: int = 2000  # Higher/lower increases/decreases the number of updates and total training steps.
    evaluate_every_steps: int = 100_000  # Evaluate at the first batch boundary at or after each milestone.
    train_seed: int = 0  # Changing this changes initialization, layouts, and action draws. Seed values have no ordered effect.
    evaluation_seeds: tuple[int, ...] = tuple(range(10000, 10080))  # More/fewer seeds reduce/increase sampling noise and cost more/less.
    torch_threads: int = 1  # More threads can help larger models but add overhead here. Fewer use less CPU concurrency.


OPEN_DEFAULT = OpenGridConfig()
MIXED_DEFAULT = CoordinationConfig()
ESCORT_DEFAULT = replace(MIXED_DEFAULT, parcels=1)
