"""Replay a saved delivery actor interactively or export one episode as an MP4."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle, Rectangle
import torch
from torch.nn.functional import one_hot

from drone_delivery.__main__ import MODES
from drone_delivery.environments import ACTION_COUNT
from drone_delivery.training import METHODS, PaperCOMATrainer, Trainer


ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    "sparse-delivery-reward": "Sparse Delivery Reward",
    "distance-potential-shaping": "Distance-Potential Shaping",
    "pickup-and-progress-rewards": "Pickup and Progress Rewards",
    "light-and-heavy-parcels": "Light and Heavy Parcels",
    "three-drone-escort": "Three-Drone Escort",
}
METHOD_NAMES = {"shared": "Shared Reward", "difference": "Dr.Reinforce", "coma": "COMA"}
DRONE_COLORS = ("#0072B2", "#D55E00", "#009E73")
FRAMES_PER_STEP = 10


@dataclass(frozen=True)
class Frame:
    """Store simulator state and cumulative deliveries for one displayed step."""

    state: object
    delivered: int
    reward: float = 0.0


def load_policy(mode, method, seed):
    """Restore the selected actor with its saved environment and policy settings."""
    directory = ROOT / f"results_{mode.replace('-', '_')}" / mode / f"{method}_seed{seed}"
    grid_type, default = MODES[mode]
    config = replace(default, **json.loads((directory / "config.json").read_text()))
    trainer_type = PaperCOMATrainer if method == "coma" else Trainer
    trainer = trainer_type(method, config, seed, grid_type)
    trainer.actor.load_state_dict(torch.load(directory / "actor.pt", map_location="cpu",
                                             weights_only=True))
    trainer.actor.eval()
    if method == "coma":
        trainer.completed_batches = config.batches
    return trainer


@torch.inference_mode()
def replay(trainer, layout_seed):
    """Sample as in evaluation and stop the display when the delivery quota is met."""
    grid = trainer.grid
    config = trainer.config
    state = grid.reset(layout_seed)
    frames = [Frame(state, 0)]
    generator = torch.Generator().manual_seed(layout_seed)
    previous = torch.zeros(config.drones, ACTION_COUNT)
    hidden = None
    for _ in range(config.horizon):
        observations, _ = grid.features(state)
        observation = torch.from_numpy(observations)
        mask = torch.from_numpy(grid.legal(state))
        if trainer.method == "coma":
            inputs = torch.cat((observation, previous, trainer.identities), dim=-1)
            logits, hidden = trainer.actor(inputs.unsqueeze(1), hidden)
            policy = trainer.bounded_policy(logits.squeeze(1), mask)
        else:
            policy = trainer.policy(observation, mask)
        action = torch.multinomial(policy.probs, 1, generator=generator).squeeze(-1)
        successor, deliveries = grid.step(state, tuple(action.tolist()))
        reward = grid.team_reward(state, successor, deliveries)
        frames.append(Frame(successor, frames[-1].delivered + deliveries, reward))
        state = successor
        if frames[-1].delivered >= config.parcels or (trainer.coordination and not grid.active(state)):
            break
        if trainer.method == "coma":
            previous = one_hot(action, ACTION_COUNT).float()
    return frames


def between(start, end, fraction):
    """Interpolate row and column for display without changing simulator state."""
    return tuple(a + (b - a) * fraction for a, b in zip(start, end))


def drone_positions(state):
    """Offset drones that occupy the same cell so all identities stay visible."""
    groups = {}
    for index, cell in enumerate(state.positions):
        groups.setdefault(cell, []).append(index)
    positions = [None] * len(state.positions)
    heavy = getattr(state, "heavy", None)
    for (row, col), drones in groups.items():
        for index, drone in enumerate(drones):
            offset = (index - (len(drones) - 1) / 2) * 0.24
            positions[drone] = (row - (0.12 if heavy == (row, col) else 0),
                                col + offset, 0.18 if len(drones) == 1 else 0.12)
    return positions


def draw_frame(ax, frame, next_frame, fraction, grid, mode, method,
               training_seed, layout_seed, final):
    """Draw parcels, formations, drone identities and delivery progress."""
    state = frame.state
    successor = next_frame.state
    current_positions = drone_positions(state)
    next_positions = drone_positions(successor)
    visible_drones = [between(start, end, fraction)
                      for start, end in zip(current_positions, next_positions)]
    size = grid.config.grid_size
    ax.clear()
    ax.set(xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for row in range(size):
        for col in range(size):
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1,
                                   facecolor="#f5f7fa", edgecolor="#c9d4df", linewidth=0.8))
    row, col = grid.depot
    ax.add_patch(Rectangle((col - 0.47, row - 0.47), 0.94, 0.94,
                           facecolor="#cbd9ec", edgecolor="#4e6285", linewidth=1.5))
    ax.text(col, row + 0.34, "DEPOT", ha="center", va="center", fontsize=8,
            color="#304566", weight="bold")
    for cell in state.ground:
        if cell is not None:
            row, col = cell
            ax.scatter(col, row, marker="s", s=115, color="#E69F00",
                       edgecolor="#754f12", linewidth=0.7, zorder=3)
    heavy = getattr(state, "heavy", None)
    carriers = getattr(state, "carriers", ())
    if heavy is not None:
        heavy_destination = getattr(successor, "heavy", None) or (
            grid.depot if next_frame.delivered > frame.delivered else heavy
        )
        row, col = between(heavy, heavy_destination, fraction)
        linked = carriers or ()
        if mode == "three-drone-escort" and carriers:
            linked = range(len(state.positions))
        for i in linked:
            y, x, _ = visible_drones[i]
            ax.plot((col, x), (row, y), color="#8a4678", linewidth=2, zorder=2)
        ax.scatter(col, row, marker="D", s=220, color="#CC79A7",
                   edgecolor="#763e67", linewidth=1, zorder=3)

    for i, (y, x, radius) in enumerate(visible_drones):
        loaded = state.carrying[i] or i in carriers
        ax.add_patch(Circle((x, y), radius, facecolor=DRONE_COLORS[i],
                            edgecolor="#ffd54f" if loaded else "white",
                            linewidth=2.2 if loaded else 1, zorder=5))
        ax.text(x, y, str(i + 1), color="white", weight="bold", fontsize=9,
                ha="center", va="center", zorder=6)
    ax.set_title(f"{SCENARIOS[mode]}  |  {METHOD_NAMES[method]}\n"
                 f"Training seed {training_seed} · Layout {layout_seed}", pad=11, fontsize=13)
    status = " · Goal completed" if final and frame.delivered >= grid.config.parcels else ""
    if final and not status:
        status = " · Goal not completed"
    ax.text(0.5, -0.06, f"Step {state.time:02d}  |  Delivered {frame.delivered}/"
            f"{grid.config.parcels}  |  Team reward {frame.reward:+.2f}{status}",
            transform=ax.transAxes, ha="center", va="top", fontsize=10)
    ax.text(0.5, -0.12, "Square: parcel   •   Diamond: heavy parcel   •   Gold outline: carrying",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#44546a")


def make_animation(trainer, frames, mode, method, training_seed, layout_seed, steps_per_second):
    """Animate transitions at an even pace with interpolated positions."""
    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=100)
    fig.subplots_adjust(left=0.09, right=0.91, top=0.85, bottom=0.17)
    last = len(frames) - 1
    total_frames = last * FRAMES_PER_STEP + 1

    def draw(index):
        """Render a real or intermediate frame while keeping counts tied to actual steps."""
        step, subframe = divmod(index, FRAMES_PER_STEP)
        draw_frame(ax, frames[step], frames[min(step + 1, last)],
                   subframe / FRAMES_PER_STEP, trainer.grid, mode, method,
                   training_seed, layout_seed, step == last)

    frame_interval = 1000 / (steps_per_second * FRAMES_PER_STEP)
    return fig, FuncAnimation(fig, draw, frames=total_frames, interval=frame_interval,
                              repeat=False)


def save_video(trainer, frames, mode, method, training_seed, layout_seed, output, fps):
    """Encode a PowerPoint-compatible H.264 clip."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, animation = make_animation(trainer, frames, mode, method, training_seed,
                                    layout_seed, fps)
    writer = FFMpegWriter(fps=fps * FRAMES_PER_STEP, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    try:
        animation.save(output, writer=writer)
    finally:
        plt.close(fig)


def main():
    """Choose an existing checkpoint and play or export a single rollout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=SCENARIOS, default="pickup-and-progress-rewards")
    parser.add_argument("--method", choices=METHODS, default="coma")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--layout-seed", type=int, default=10000)
    parser.add_argument("--fps", type=int, default=2, help="Simulation steps per second.")
    parser.add_argument("--output", type=Path, help="MP4 path. Omit to open a window.")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    trainer = load_policy(args.mode, args.method, args.seed)
    frames = replay(trainer, args.layout_seed)
    if args.output:
        save_video(trainer, frames, args.mode, args.method, args.seed,
                   args.layout_seed, args.output, args.fps)
    else:
        fig, animation = make_animation(trainer, frames, args.mode, args.method, args.seed,
                                        args.layout_seed, args.fps)
        plt.show()


if __name__ == "__main__":
    main()
