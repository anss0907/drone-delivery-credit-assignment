"""Export one short, reproducible seed-2 replay per scenario and method."""

import csv

import matplotlib

matplotlib.use("Agg")

from animate_delivery import ROOT, SCENARIOS, load_policy, replay, save_video
from drone_delivery.training import METHODS


SEED = 2
FPS = 2
OUTPUT = ROOT / "presentation" / "vidoes"


def rank(frames, depot):
    """Prefer more deliveries, then formation, then a short or near-depot rollout."""
    last = frames[-1]
    progression = [frame.state for frame in frames if getattr(frame.state, "carriers", ())]
    if progression:
        depot_distance = min(abs(s.heavy[0] - depot[0]) + abs(s.heavy[1] - depot[1]) for s in progression)
    else:
        depot_distance = 0
    return (-last.delivered, not bool(progression), depot_distance, len(frames))


def choose_episode(trainer):
    """Select the shortest successful held-out replay or a transparent failure example."""
    seeds = trainer.config.evaluation_seeds
    goal = trainer.config.parcels
    candidates = [(seed, replay(trainer, seed)) for seed in seeds]
    successful = [(seed, frames) for seed, frames in candidates if frames[-1].delivered >= goal]
    if successful:
        return min(successful, key=lambda item: (len(item[1]), item[0]))
    return min(candidates, key=lambda item: (rank(item[1], trainer.grid.depot), item[0]))


def main():
    """Save MP4s and document which layout and outcome each clip represents."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in SCENARIOS:
        for method in METHODS:
            trainer = load_policy(mode, method, SEED)
            layout_seed, frames = choose_episode(trainer)
            delivered, goal = frames[-1].delivered, trainer.config.parcels
            completed = delivered >= goal
            status = "" if completed else "_goal-not-completed"
            filename = f"{mode}_{method}_seed{SEED}{status}.mp4"
            save_video(trainer, frames, mode, method, SEED, layout_seed, OUTPUT / filename, FPS)
            rows.append({"file": filename, "scenario": mode, "method": method,
                         "training_seed": SEED, "layout_seed": layout_seed,
                         "steps": frames[-1].state.time, "deliveries": delivered,
                         "goal": goal, "goal_completed": completed})
            print(f"{filename} · layout {layout_seed} · {delivered}/{goal} deliveries", flush=True)
    with (OUTPUT / "video_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
