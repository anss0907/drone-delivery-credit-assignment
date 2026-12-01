"""Train Shared reward, Dr.Reinforce, or COMA across five delivery scenarios."""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from .config import ESCORT_DEFAULT, MIXED_DEFAULT, OPEN_DEFAULT
from .environments import EscortGrid, MixedGrid, OpenGrid
from .training import (METHODS, PAPER_SETTINGS, PaperCOMATrainer, Trainer, RMSPROP_ALPHA,
                       TARGET_UPDATE_STEPS, EPSILON_START, EPSILON_END, EPSILON_ANNEAL)

MODES = {
    "sparse-delivery-reward": (OpenGrid, replace(OPEN_DEFAULT, reward_mode="standard", shaping_weight=0.0)),
    "distance-potential-shaping": (OpenGrid, replace(OPEN_DEFAULT, horizon=60, episodes_per_batch=16,
                                           reward_mode="standard", shaping_weight=0.05)),
    "pickup-and-progress-rewards": (OpenGrid, replace(OPEN_DEFAULT, horizon=60, episodes_per_batch=16,
                                        reward_mode="events", shaping_weight=0.0)),
    "light-and-heavy-parcels": (MixedGrid, MIXED_DEFAULT),
    "three-drone-escort": (EscortGrid, ESCORT_DEFAULT),
}


def main():
    """Select the environment and save a run per requested method."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="coma")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batches", type=int, default=10_000)
    parser.add_argument("--episodes-per-batch", type=int,
                        help="Override the historical batch size. The paper uses 10 for three agents.")
    parser.add_argument("--horizon", type=int, help="Override the historical episode step limit.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.batches, args.episodes_per_batch or 1, args.horizon or 1) < 1 or args.seed < 0:
        parser.error("Training sizes must be positive and the seed nonnegative.")
    if args.episodes_per_batch == 0 or args.horizon == 0:
        parser.error("Training sizes must be positive.")
    grid_type, defaults = MODES[args.mode]
    base_config = replace(defaults, batches=args.batches, train_seed=args.seed,
                          episodes_per_batch=args.episodes_per_batch or defaults.episodes_per_batch,
                          horizon=args.horizon or defaults.horizon)

    methods = METHODS if args.method == "all" else (args.method,)
    for method in methods:
        config = replace(base_config, **PAPER_SETTINGS) if method == "coma" else base_config
        driver = PaperCOMATrainer if method == "coma" else Trainer
        directory = args.out_dir / args.mode / f"{method}_seed{args.seed}"
        directory.mkdir(parents=True, exist_ok=False)
        trainer = driver(method, config, args.seed, grid_type)
        (directory / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
        if method == "coma":
            metadata = dict(optimizer="RMSprop", rmsprop_alpha=RMSPROP_ALPHA,
                            target_sync_critic_updates=TARGET_UPDATE_STEPS,
                            epsilon_start=EPSILON_START, epsilon_end=EPSILON_END,
                            epsilon_anneal_batches=EPSILON_ANNEAL)
            (directory / "paper_settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
        interval_started = perf_counter()
        partial_line = False

        def report_step(step):
            """Print elapsed seconds at CLI training-step milestones."""
            nonlocal interval_started, partial_line
            if step % 3000 == 0:
                now = perf_counter()
                partial_line = step % 30000 != 0
                print(f"{now - interval_started:.2f},",
                      end=" " if partial_line else "\n", flush=True)
                interval_started = now

        with (directory / "metrics.csv").open("w", newline="") as stream, (
            directory / "episodes.csv"
        ).open("w", newline="") as episode_stream:
            checkpoint_writer = episode_writer = None

            def record_episode(row):
                """Write a training or evaluation episode from Trainer.metrics."""
                nonlocal episode_writer
                if episode_writer is None:
                    episode_writer = csv.DictWriter(episode_stream, fieldnames=list(row))
                    episode_writer.writeheader()
                episode_writer.writerow(row)

            for row in trainer.metrics(record_episode, report_step):
                if checkpoint_writer is None:
                    checkpoint_writer = csv.DictWriter(stream, fieldnames=list(row))
                    checkpoint_writer.writeheader()
                checkpoint_writer.writerow(row)
                stream.flush()
                episode_stream.flush()
        if partial_line:
            print(flush=True)
        torch.save(trainer.actor.state_dict(), directory / "actor.pt")
        print(f"COMPLETE {method} seed {args.seed} · {row['training_steps']} training steps"
              f" · saved CSVs and actor to {directory}", flush=True)


if __name__ == "__main__":
    main()
