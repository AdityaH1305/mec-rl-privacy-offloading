"""
evaluate_and_plot.py
====================
Full evaluation and visualization pipeline for the MEC offloading project.

Compares the trained PPO agent against a Random baseline across 1000 steps
and generates publication-quality plots for:
  1. Reward vs Time
  2. Latency vs Time
  3. Privacy Leakage vs Time
  4. Offloading Ratio vs Time

Outputs:
  - Console summary statistics
  - PNG plots saved to results/graphs/
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env.mec_env import MECEnv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
NUM_EVAL_STEPS = 1000
MODEL_PATH = "ppo_mec"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
GRAPHS_DIR = os.path.join(RESULTS_DIR, "graphs")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")

# Metrics to collect from the info dict
METRIC_KEYS = [
    "reward", "latency", "energy", "accuracy",
    "privacy_loss", "offload_ratio", "frame_rate", "resolution",
]


# ---------------------------------------------------------------------------
# Data collection helpers
# ---------------------------------------------------------------------------
def collect_ppo_metrics(env, model, n_steps):
    """Run the trained PPO agent deterministically and collect metrics."""
    metrics = {k: [] for k in METRIC_KEYS}
    obs, _ = env.reset(seed=0)

    for _ in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        metrics["reward"].append(reward)
        for k in METRIC_KEYS:
            if k != "reward":
                metrics[k].append(info[k])

        if terminated or truncated:
            obs, _ = env.reset()

    return metrics


def collect_random_metrics(env, n_steps):
    """Run a uniformly random policy and collect the same metrics."""
    metrics = {k: [] for k in METRIC_KEYS}
    obs, _ = env.reset(seed=0)

    for _ in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        metrics["reward"].append(reward)
        for k in METRIC_KEYS:
            if k != "reward":
                metrics[k].append(info[k])

        if terminated or truncated:
            obs, _ = env.reset()

    return metrics


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def setup_style():
    """Configure matplotlib for clean, publication-quality plots."""
    plt.rcParams.update({
        "figure.figsize": (10, 5),
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "lines.linewidth": 1.0,
        "lines.markersize": 0,
    })


def moving_average(data, window=20):
    """Compute a simple moving average for smoother curves."""
    if len(data) < window:
        return np.array(data)
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def plot_metric(
    ppo_data, random_data, ylabel, title, filename, color_ppo="#2196F3",
    color_random="#F44336", invert=False,
):
    """
    Plot a single metric: PPO vs Random, with smoothed overlay.

    Parameters
    ----------
    ppo_data, random_data : list[float]
        Raw metric values for each policy.
    ylabel, title, filename : str
        Axis label, figure title, and output filename.
    color_ppo, color_random : str
        Hex colors for the two policies.
    invert : bool
        If True, lower is better (used only for annotation).
    """
    fig, ax = plt.subplots()

    steps = np.arange(len(ppo_data))

    # Raw data (faint)
    ax.plot(steps, ppo_data, alpha=0.15, color=color_ppo, linewidth=0.5)
    ax.plot(steps, random_data, alpha=0.15, color=color_random, linewidth=0.5)

    # Smoothed overlay
    window = 20
    ppo_smooth = moving_average(ppo_data, window)
    rand_smooth = moving_average(random_data, window)
    offset = window // 2

    ax.plot(
        steps[offset: offset + len(ppo_smooth)], ppo_smooth,
        color=color_ppo, linewidth=2.0, label="PPO (trained)",
    )
    ax.plot(
        steps[offset: offset + len(rand_smooth)], rand_smooth,
        color=color_random, linewidth=2.0, label="Random baseline",
    )

    # Mean lines (dashed)
    ppo_mean = np.mean(ppo_data)
    rand_mean = np.mean(random_data)
    ax.axhline(ppo_mean, color=color_ppo, linestyle="--", alpha=0.5, linewidth=1)
    ax.axhline(rand_mean, color=color_random, linestyle="--", alpha=0.5, linewidth=1)

    # Annotate means
    ax.text(
        len(ppo_data) * 0.98, ppo_mean,
        f"  PPO avg: {ppo_mean:.3f}",
        va="bottom", ha="right", fontsize=9, color=color_ppo,
        fontweight="bold",
    )
    ax.text(
        len(random_data) * 0.98, rand_mean,
        f"  Random avg: {rand_mean:.3f}",
        va="top", ha="right", fontsize=9, color=color_random,
        fontweight="bold",
    )

    ax.set_xlabel("Evaluation Step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.9)

    fig.tight_layout()
    path = os.path.join(GRAPHS_DIR, filename)
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def generate_all_plots(ppo_metrics, random_metrics):
    """Generate all four comparison plots."""
    setup_style()

    plot_configs = [
        {
            "key": "reward",
            "ylabel": "Reward",
            "title": "Reward over Time  |  PPO vs Random",
            "filename": "results_reward.png",
        },
        {
            "key": "latency",
            "ylabel": "Latency (s)",
            "title": "Latency over Time  |  PPO vs Random",
            "filename": "results_latency.png",
            "invert": True,
        },
        {
            "key": "privacy_loss",
            "ylabel": "Privacy Leakage |z - z_noisy|",
            "title": "Privacy Leakage over Time  |  PPO vs Random",
            "filename": "results_privacy.png",
            "invert": True,
        },
        {
            "key": "offload_ratio",
            "ylabel": "Offloading Ratio (z)",
            "title": "Offloading Ratio over Time  |  PPO vs Random",
            "filename": "results_offloading.png",
        },
        {
            "key": "frame_rate",
            "ylabel": "Frame Rate (FPS)",
            "title": "Frame Rate over Time  |  PPO vs Random",
            "filename": "results_framerate.png",
        },
        {
            "key": "resolution",
            "ylabel": "Resolution (px)",
            "title": "Resolution over Time  |  PPO vs Random",
            "filename": "results_resolution.png",
        },
    ]

    for cfg in plot_configs:
        plot_metric(
            ppo_data=ppo_metrics[cfg["key"]],
            random_data=random_metrics[cfg["key"]],
            ylabel=cfg["ylabel"],
            title=cfg["title"],
            filename=cfg["filename"],
            invert=cfg.get("invert", False),
        )


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def print_summary(ppo_metrics, random_metrics):
    """Print a formatted summary comparison table."""
    print("\n" + "=" * 64)
    print("  EVALUATION SUMMARY  |  PPO vs Random Baseline")
    print("=" * 64)

    header = f"{'Metric':<20} {'PPO (mean)':>12} {'Random (mean)':>14} {'Improvement':>13}"
    print(header)
    print("-" * 64)

    compare_keys = [
        ("Reward",          "reward",         False),
        ("Latency (s)",     "latency",        True),   # lower is better
        ("Energy (J)",      "energy",         True),   # lower is better
        ("Accuracy",        "accuracy",       False),  # higher is better
        ("Privacy Loss",    "privacy_loss",   True),   # lower is better
        ("Offload Ratio",   "offload_ratio",  False),
        ("Frame Rate",      "frame_rate",     False),
        ("Resolution",      "resolution",     False),
    ]

    for label, key, lower_better in compare_keys:
        ppo_val = np.mean(ppo_metrics[key])
        rand_val = np.mean(random_metrics[key])

        if lower_better:
            pct = ((rand_val - ppo_val) / (rand_val + 1e-9)) * 100
        else:
            pct = ((ppo_val - rand_val) / (rand_val + 1e-9)) * 100

        sign = "+" if pct >= 0 else ""
        print(f"  {label:<18} {ppo_val:>12.4f} {rand_val:>14.4f} {sign}{pct:>11.1f}%")

    print("=" * 64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # ---- Create output directories ----
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    # ---- Load model ----
    print(f"Loading trained model from: {MODEL_PATH}")
    model = PPO.load(MODEL_PATH)

    # ---- Collect PPO metrics ----
    print(f"\nEvaluating PPO agent ({NUM_EVAL_STEPS} steps, deterministic)...")
    env_ppo = MECEnv()
    ppo_metrics = collect_ppo_metrics(env_ppo, model, NUM_EVAL_STEPS)

    # ---- Collect Random baseline metrics ----
    print(f"Evaluating Random baseline ({NUM_EVAL_STEPS} steps)...")
    env_rand = MECEnv()
    random_metrics = collect_random_metrics(env_rand, NUM_EVAL_STEPS)

    # ---- Print summary ----
    print_summary(ppo_metrics, random_metrics)

    # ---- Generate plots ----
    print("\nGenerating plots...")
    generate_all_plots(ppo_metrics, random_metrics)

    # ---- Save raw metrics to CSV for reproducibility ----
    csv_path = os.path.join(LOGS_DIR, "evaluation_metrics.csv")
    with open(csv_path, "w") as f:
        # Header
        cols = [f"ppo_{k}" for k in METRIC_KEYS] + [f"random_{k}" for k in METRIC_KEYS]
        f.write(",".join(cols) + "\n")
        # Data rows
        for i in range(NUM_EVAL_STEPS):
            row = [str(ppo_metrics[k][i]) for k in METRIC_KEYS]
            row += [str(random_metrics[k][i]) for k in METRIC_KEYS]
            f.write(",".join(row) + "\n")
    print(f"  Saved: {csv_path}")

    print("\nDone! All results saved to results/")


if __name__ == "__main__":
    main()
