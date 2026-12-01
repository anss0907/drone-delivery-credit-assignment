"""Generate the report figures from the 75 finalized delivery experiments."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "report" / "images"
MODES = {
    "sparse-delivery-reward": ("results_sparse_delivery_reward", "Sparse Delivery Reward"),
    "distance-potential-shaping": ("results_distance_potential_shaping", "Distance-Potential Shaping"),
    "pickup-and-progress-rewards": ("results_pickup_and_progress_rewards", "Pickup and Progress Rewards"),
    "light-and-heavy-parcels": ("results_light_and_heavy_parcels", "Light and Heavy Parcels"),
    "three-drone-escort": ("results_three_drone_escort", "Three-Drone Escort"),
}
METHODS = {
    "shared": ("Shared reward (Central-V)", "#0072B2", "o"),
    "difference": ("Dr.Reinforce", "#D55E00", "s"),
    "coma": ("COMA", "#009E73", "^"),
}
SEEDS = range(5)
OPEN_MODES = tuple(MODES)[:3]
COORDINATION_MODES = tuple(MODES)[3:]


def load_results():
    """Read evaluation checkpoints and require all five completed seeds per method."""
    results = {}
    for mode, (folder, _) in MODES.items():
        results[mode] = {}
        for method in METHODS:
            runs = []
            for seed in SEEDS:
                path = ROOT / folder / mode / f"{method}_seed{seed}" / "metrics.csv"
                with path.open(newline="", encoding="utf-8") as stream:
                    checkpoints = [
                        {key: float(value) for key, value in row.items()
                         if key != "method" and value}
                        for row in csv.DictReader(stream) if row["eval_deliveries"]
                    ]
                if (not checkpoints or checkpoints[-1]["batch"] != 10_000
                        or not (path.parent / "actor.pt").is_file()):
                    raise ValueError(f"Incomplete run: {path.parent}")
                runs.append(checkpoints)
            results[mode][method] = runs
    return results


def outcome(mode):
    """Return the primary metric, display multiplier and axis label for a mode."""
    if mode in OPEN_MODES:
        return "eval_deliveries", 1, "Deliveries per episode"
    return "eval_success_rate", 100, "Full delivery success (%)"


def common_budget(methods):
    """Find the largest step count reached by every seed of every method."""
    return min(run[-1]["training_steps"] for runs in methods.values() for run in runs)


def save(fig, filename):
    """Write a vector PDF with embedded TrueType fonts for Overleaf."""
    path = IMAGES / filename
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(path.relative_to(ROOT))


def style_axes(axes):
    """Make plot grids and borders secondary to the data."""
    for ax in np.asarray(axes).flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.55)
        ax.set_axisbelow(True)


def method_legend(ax):
    """Add identical method labels and markers across figures."""
    handles = [Line2D([0], [0], color=color, marker=marker, label=label)
               for label, color, marker in METHODS.values()]
    ax.legend(handles=handles, loc="center", ncol=3, frameon=False,
              borderaxespad=0, columnspacing=1.1)
    ax.set_axis_off()


def plot_learning_curves(results, step_limit=None):
    """Compare interpolated mean curves and sample SD at matched environment steps."""
    fig = plt.figure(figsize=(9.4, 4.85), layout="constrained")
    grid = fig.add_gridspec(3, 6, height_ratios=(1, 1, 0.12))
    axes = [fig.add_subplot(grid[0, i:i + 2]) for i in (0, 2, 4)]
    axes.extend(fig.add_subplot(grid[1, i:i + 3]) for i in (0, 3))
    style_axes(axes)
    for ax, mode in zip(axes, MODES):
        methods = results[mode]
        metric, scale, label = outcome(mode)
        budget = common_budget(methods)
        if step_limit is not None:
            budget = min(budget, step_limit)
        # Evaluate interpolation at every observed checkpoint inside the common interval.
        steps = sorted({budget} | {row["training_steps"] for runs in methods.values()
                                   for run in runs for row in run
                                   if row["training_steps"] <= budget})
        x = np.array(steps) / 1_000_000
        for index, (method, (_, color, marker)) in enumerate(METHODS.items()):
            curves = np.array([
                np.interp(steps, [r["training_steps"] for r in run],
                          [r[metric] * scale for r in run])
                for run in methods[method]
            ])
            mean = curves.mean(axis=0)
            sd = curves.std(axis=0, ddof=1)
            ceiling = 100 if scale == 100 else float("inf")
            ax.fill_between(x, np.maximum(0, mean - sd), np.minimum(ceiling, mean + sd),
                            color=color, alpha=0.13, linewidth=0)
            ax.plot(x, mean, color=color, linestyle=("-", "--", "-.")[index],
                    marker=marker, markevery=(index * 9, max(25, len(steps) // 7)),
                    markersize=2.8)
        ax.set(title=MODES[mode][1], ylabel=label, xlabel="Training steps (millions)",
               xlim=(0, budget / 1_000_000))
        ax.set_ylim(0, 102 if scale == 100 else 28)
    method_legend(fig.add_subplot(grid[2, :]))
    filename = "learning-curves.pdf" if step_limit is None else "learning-curves-first-3m-steps.pdf"
    save(fig, filename)


def plot_final_performance(results):
    """Show unaggregated final outcomes connected by training seed within each mode."""
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 4.15), layout="constrained")
    style_axes(axes)
    for ax, mode in zip(axes.flat, MODES):
        metric, scale, label = outcome(mode)
        values = np.array([[run[-1][metric] * scale for run in results[mode][m]]
                           for m in METHODS])
        for seed in SEEDS:
            offset = (seed - 2) * 0.055
            x = np.arange(3) + offset
            ax.plot(x, values[:, seed], color="#666666", alpha=0.42, linewidth=0.8)
            for index, (_, color, marker) in enumerate(METHODS.values()):
                ax.scatter(x[index], values[index, seed], color=color, marker=marker,
                           edgecolor="white", linewidth=0.32, s=29, zorder=3)
        ax.set(title=MODES[mode][1], ylabel=label, xlim=(-0.28, 2.28))
        ax.set_xticks((0, 1, 2), ("Shared", "Difference", "COMA"))
        if scale == 100:
            ax.set_ylim(-4, 105)
        elif mode != "pickup-and-progress-rewards":
            ax.set_ylim(0, 28)
    method_legend(axes[1, 2])
    save(fig, "final-performance.pdf")


def plot_sample_efficiency(results):
    """Show when individual seeds first meet the task's performance threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.55), layout="constrained")
    style_axes(axes)
    for ax, modes, title in zip(
        axes, (OPEN_MODES, COORDINATION_MODES),
        ("First checkpoint at 20 deliveries per episode", "First checkpoint at 50% full success"),
    ):
        for row, mode in enumerate(modes):
            metric, scale, _ = outcome(mode)
            budget = common_budget(results[mode])
            for index, (method, (_, color, marker)) in enumerate(METHODS.items()):
                hits = [
                    next((r["training_steps"] / 1_000_000 for r in run
                          if r["training_steps"] <= budget
                          and r[metric] * scale >= (20 if scale == 1 else 50)), np.nan)
                    for run in results[mode][method]
                ]
                y = row + (index - 1) * 0.22
                observed = np.isfinite(hits)
                offsets = (np.arange(len(SEEDS)) - 2) * 0.028
                hit_array = np.array(hits)
                ax.scatter(hit_array[observed], y + offsets[observed], marker=marker,
                           color=color, s=22, zorder=3)
                ax.text(1.02, y, f"{sum(observed)}/5", transform=ax.get_yaxis_transform(),
                        color=color, va="center", clip_on=False, fontsize=8)
        ax.set(title=title, xlabel="Training steps (millions)")
        ax.set_yticks(range(len(modes)), [MODES[mode][1] for mode in modes])
        ax.set_ylim(len(modes) - 0.52, -0.52)
    save(fig, "steps-to-performance-threshold.pdf")


def plot_coordination(results):
    """Contrast acquiring a heavy parcel with ultimately delivering it."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.7), layout="constrained", sharey=True)
    style_axes(axes)
    for ax, mode in zip(axes, COORDINATION_MODES):
        for index, (method, (_, color, marker)) in enumerate(METHODS.items()):
            for seed, run in enumerate(results[mode][method]):
                x = index + (seed - 2) * 0.07
                end = run[-1]
                pickup, delivery = 100 * end["eval_heavy_pickups"], 100 * end["eval_heavy_deliveries"]
                ax.plot((x, x), (delivery, pickup), color=color, alpha=0.45, linewidth=1)
                ax.scatter(x, pickup, facecolor="white", edgecolor=color,
                           marker=marker, s=32, linewidth=0.95, zorder=3)
                ax.scatter(x, delivery, color=color, marker=marker, s=20, zorder=4)
        ax.set(title=MODES[mode][1], ylim=(-5, 105))
        ax.set_xticks((0, 1, 2), ("Shared", "Difference", "COMA"))
    axes[0].set_ylabel("Final evaluation episodes (%)")
    save(fig, "heavy-parcel-pickup-and-delivery.pdf")


def plot_policy_diagnostics(results):
    """Plot open-grid delivery shares by drone and policy entropy across settings."""
    fig = plt.figure(figsize=(8.5, 4.75), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=(0.12, 1, 1, 0.12))
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(2)]
                     for row in (1, 2)])
    style_axes(axes)
    drone_colors = ("#4477AA", "#EE6677", "#228833")
    drone_handles = []
    short_methods = ("Shared", "Dr.Reinforce", "COMA")
    for ax, mode in zip(axes.flat, OPEN_MODES):
        shares = []
        for method in METHODS:
            counts = np.array([
                [run[-1][f"eval_drone_{drone}_deliveries"] for drone in (1, 2, 3)]
                for run in results[mode][method]
            ])
            totals = counts.sum(axis=1)
            shares.append(np.mean(counts[totals > 0] / totals[totals > 0, None], axis=0))
        shares = 100 * np.array(shares)
        start = np.zeros(len(METHODS))
        for drone, color in enumerate(drone_colors):
            bar = ax.barh(range(len(METHODS)), shares[:, drone], left=start,
                          color=color, height=0.65, label=f"Drone {drone + 1}")
            if ax is axes[0, 0]:
                drone_handles.append(bar)
            start += shares[:, drone]
        for boundary in (100 / 3, 200 / 3):
            ax.axvline(boundary, color="#191919", linestyle="--", linewidth=0.8)
        ax.set(title=MODES[mode][1], xlabel="Share of credited deliveries (%)",
               xlim=(0, 100), ylim=(len(METHODS) - 0.5, -0.5))
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.set_yticks(range(len(METHODS)), short_methods)
    drone_legend = fig.add_subplot(grid[0, :])
    drone_legend.legend(handles=drone_handles, ncol=3, frameon=False, loc="center")
    drone_legend.set_axis_off()
    ax = axes[1, 1]
    for index, (method, (_, color, marker)) in enumerate(METHODS.items()):
        entropies = np.array([[run[-1]["eval_normalized_entropy"]
                               for run in results[mode][method]] for mode in MODES])
        ax.errorbar(entropies.mean(axis=1), np.arange(len(MODES)) + (index - 1) * 0.2,
                    xerr=entropies.std(axis=1, ddof=1), color=color, marker=marker,
                    markersize=3.5, capsize=2, linestyle="none", label=short_methods[index])
    ax.set(title="Final policy entropy", xlabel="Normalized entropy",
           xlim=(-0.035, 1.035), ylim=(len(MODES) - 0.5, -0.5))
    ax.set_yticks(range(len(MODES)), [label for _, label in MODES.values()])
    method_legend(fig.add_subplot(grid[3, :]))
    save(fig, "delivery-shares-and-policy-entropy.pdf")


def critic_updates(mode, method, seed, batches):
    """Count optimizer steps from the trainer schedule and recorded episode lengths."""
    if method == "difference":
        return 0
    if method == "shared":
        return batches
    if mode in OPEN_MODES:
        return 60 * batches
    folder, _ = MODES[mode]
    episodes = ROOT / folder / mode / f"coma_seed{seed}" / "episodes.csv"
    longest = {}
    with episodes.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["phase"] == "train":
                batch = int(row["batch"])
                longest[batch] = max(longest.get(batch, 0), int(row["active_steps"]))
    if len(longest) != batches:
        raise ValueError(f"Missing training batches in {episodes}")
    return sum(longest.values())


def plot_computation(results):
    """Compare training work using counts unaffected by parallel execution."""
    fig = plt.figure(figsize=(9.4, 3.0), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.14))
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for row, mode in enumerate(MODES):
        for index, (method, (_, color, marker)) in enumerate(METHODS.items()):
            samples = [[], []]
            for seed, run in enumerate(results[mode][method]):
                final = run[-1]
                frequency = 1_000 / final["training_steps"]
                samples[0].append(frequency * final["simulator_queries"])
                samples[1].append(frequency * critic_updates(
                    mode, method, seed, int(final["batch"])))
            for ax, observations in zip(axes, samples):
                ax.errorbar(np.mean(observations), row + (index - 1) * 0.22,
                            xerr=np.std(observations, ddof=1), color=color,
                            marker=marker, capsize=2, linewidth=1)
        axes[0].set_yticks(range(len(MODES)), [label for _, label in MODES.values()])
        axes[1].set_yticks(range(len(MODES)), [])
    for ax, label in zip(axes, ("Extra simulator transitions", "Critic optimizer steps")):
        ax.set(xlabel=f"{label} per 1,000 training steps", ylim=(len(MODES) - 0.5, -0.5))
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    method_legend(fig.add_subplot(grid[1, :]))
    save(fig, "computational-work.pdf")


def plot_coordination_outcomes(results):
    """Compare reference return and capped completion time on each coordination task."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.65), layout="constrained")
    style_axes(axes)
    for ax, mode in zip(axes, COORDINATION_MODES):
        for method, (label, color, marker) in METHODS.items():
            endpoints = [run[-1] for run in results[mode][method]]
            ax.scatter([r["eval_mean_completion_step_capped"] for r in endpoints],
                       [r["eval_team_return"] for r in endpoints],
                       color=color, marker=marker, s=31, alpha=0.85, label=label)
        ax.set(title=MODES[mode][1], xlabel="Mean capped completion (steps)")
    axes[0].set_ylabel("Mean reference team return")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "coordination-return-and-completion.pdf")


def plot_environment():
    """Draw legal illustrative layouts using the simulator's grid coordinates."""
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.6), layout="constrained")
    layouts = [
        ("Open grid", [(1, 1), (4, 1), (4, 4)], [(1, 4), (2, 0), (5, 4)], None),
        ("Light and Heavy Parcels", [(2, 4), (4, 4), (4, 1)], [(1, 1)], (3, 4)),
        ("Three-Drone Escort", [(1, 2), (2, 1), (2, 3)], [], (2, 2)),
    ]
    for ax, (title, drones, parcels, heavy) in zip(axes, layouts):
        ax.set(title=title, xlim=(-0.5, 5.5), ylim=(5.5, -0.5), aspect="equal")
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.tick_params(length=0, labelsize=7)
        for row in range(6):
            for column in range(6):
                ax.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1,
                                       facecolor="#fafafa", edgecolor="#ddd", linewidth=0.55))
        ax.add_patch(Rectangle((2.5, 2.5), 1, 1, facecolor="#F0E442", alpha=0.55))
        ax.text(3, 3, "Depot", ha="center", va="center", fontsize=6.5)
        for row, column in parcels:
            ax.scatter(column, row, marker="s", color="#E69F00", s=42)
        if heavy:
            ax.scatter(heavy[1], heavy[0], marker="D", color="#CC79A7", s=53)
        for index, (row, column) in enumerate(drones, start=1):
            ax.scatter(column, row, color="#0072B2", s=75)
            ax.text(column, row, str(index), fontsize=6.5, color="white",
                    weight="bold", ha="center", va="center")
        ax.spines[:].set_visible(False)
    save(fig, "environment-layouts.pdf")


def main():
    """Regenerate every figure used in the Overleaf report."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})
    results = load_results()
    IMAGES.mkdir(parents=True, exist_ok=True)
    plot_environment()
    plot_learning_curves(results, step_limit=3_000_000)
    plot_final_performance(results)
    plot_sample_efficiency(results)
    plot_coordination(results)
    plot_policy_diagnostics(results)
    plot_computation(results)
    plot_coordination_outcomes(results)


if __name__ == "__main__":
    main()
