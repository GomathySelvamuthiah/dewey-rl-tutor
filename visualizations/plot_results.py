"""
Publication-quality plotting script for the Dewey RL tutoring system.

Loads episode logs and skill-gain history directly from the orchestrator
and metrics tool, then writes three PNG figures to visualizations/:

  learning_curve.png    — raw rewards + 20-ep rolling average,
                          DQN phase shaded blue, PPO phase shaded coral.
  dqn_vs_ppo.png        — smoothed DQN and PPO reward curves on shared axes.
  skill_gain.png        — avg student skill gain per 100-episode block.

Run from the project root:
    python visualizations/plot_results.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.train import build_components, train, NUM_EPISODES, STUDENT_ID

# ---------------------------------------------------------------------------
# Global style — applied once, inherited by all figures
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi":          150,
    "figure.facecolor":    "white",
    "axes.facecolor":      "#f9f9f9",
    "axes.edgecolor":      "#cccccc",
    "axes.grid":           True,
    "grid.color":          "#e0e0e0",
    "grid.linewidth":      0.8,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "font.family":         "sans-serif",
    "font.size":           11,
    "axes.titlesize":      14,
    "axes.titleweight":    "bold",
    "axes.labelsize":      12,
    "xtick.labelsize":     10,
    "ytick.labelsize":     10,
    "legend.framealpha":   0.9,
    "legend.edgecolor":    "#cccccc",
    "legend.fontsize":     10,
    "lines.linewidth":     1.8,
})

# Palette — consistent across all three plots
C_DQN     = "#4C88C4"   # steel blue
C_PPO     = "#E07060"   # coral
C_SHADE_DQN = "#D0E4F5"
C_SHADE_PPO = "#FAE0DC"
C_ROLL    = "#2A2A2A"   # near-black for rolling average

VIZ_DIR = ROOT / "visualizations"

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def rolling_average(values: list[float], window: int) -> list[float]:
    """Causal rolling mean with min_periods=1 (no leading NaN gap)."""
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(float(np.mean(values[start : i + 1])))
    return out


def phase_boundary(episode_log: list[dict]) -> int | None:
    """First 1-based episode index where the PPO phase starts."""
    for i, entry in enumerate(episode_log):
        if entry["agent"] == "PPO":
            return i + 1
    return None


def savefig(fig: plt.Figure, name: str) -> None:
    # tight_layout() is called here so every figure is guaranteed compact
    # margins regardless of whether the calling function remembered to do it.
    fig.tight_layout()
    path = VIZ_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# Plot 1 — Learning curve
# ---------------------------------------------------------------------------

def plot_learning_curve(episode_log: list[dict]) -> None:
    """
    Full 500-episode reward trace with rolling average overlay.

    DQN phase is shaded in pale blue; PPO phase in pale coral.  A vertical
    dashed rule marks the exact transition episode.  The rolling average is
    plotted in near-black so it reads clearly against both phase colours.
    """
    rewards   = [e["total_reward"] for e in episode_log]
    episodes  = list(range(1, len(rewards) + 1))
    roll      = rolling_average(rewards, window=20)
    boundary  = phase_boundary(episode_log)

    fig, ax = plt.subplots(figsize=(12, 5))

    # Phase shading — drawn first so lines appear on top
    if boundary:
        ax.axvspan(1,          boundary - 0.5, color=C_SHADE_DQN, label="DQN phase")
        ax.axvspan(boundary - 0.5, len(rewards), color=C_SHADE_PPO, label="PPO phase")

    # Raw reward trace
    ax.plot(episodes, rewards,
            color=C_PPO, alpha=0.30, linewidth=0.8, zorder=2, label="Episode reward")

    # Rolling average
    ax.plot(episodes, roll,
            color=C_ROLL, linewidth=2.2, zorder=3, label="20-ep rolling avg")

    # Phase boundary rule
    if boundary:
        ax.axvline(boundary, color="#888888", linestyle="--",
                   linewidth=1.2, zorder=4, label=f"DQN→PPO (ep {boundary})")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Dewey RL Tutor — Learning Curve (500 Episodes)")
    ax.set_xlim(1, len(rewards))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.legend(loc="lower right")
    fig.tight_layout()
    savefig(fig, "learning_curve.png")


# ---------------------------------------------------------------------------
# Plot 2 — DQN vs PPO on shared axes
# ---------------------------------------------------------------------------

def plot_dqn_vs_ppo(episode_log: list[dict]) -> None:
    """
    Smoothed reward curves for both agents plotted on the same axes.

    X-axis uses global episode numbers so the viewer sees where in the
    500-episode run each agent was active.  Both curves carry the same
    rolling window so their smoothing levels are directly comparable.
    """
    dqn_entries = [(i + 1, e["total_reward"]) for i, e in enumerate(episode_log) if e["agent"] == "DQN"]
    ppo_entries = [(i + 1, e["total_reward"]) for i, e in enumerate(episode_log) if e["agent"] == "PPO"]

    fig, ax = plt.subplots(figsize=(12, 5))

    for entries, colour, label in (
        (dqn_entries, C_DQN, "DQN"),
        (ppo_entries, C_PPO, "PPO"),
    ):
        if not entries:
            continue
        eps, rews = zip(*entries)
        eps, rews = list(eps), list(rews)

        # Raw trace (faint)
        ax.plot(eps, rews, color=colour, alpha=0.20, linewidth=0.8)

        # Smoothed trace — use a window proportional to phase length so
        # both curves look equally smoothed regardless of how many episodes
        # each agent ran
        win   = min(20, max(len(rews) // 5, 1))
        roll  = rolling_average(rews, window=win)
        ax.plot(eps, roll, color=colour, linewidth=2.4, label=f"{label} ({len(rews)} ep, {win}-ep smooth)")

        # Annotate peak
        peak_idx = int(np.argmax(roll))
        ax.annotate(
            f"peak {roll[peak_idx]:.1f}",
            xy=(eps[peak_idx], roll[peak_idx]),
            xytext=(eps[peak_idx], roll[peak_idx] + 4),
            ha="center", fontsize=9, color=colour,
            arrowprops=dict(arrowstyle="-", color=colour, lw=0.8),
        )

    # Phase boundary
    boundary = phase_boundary(episode_log)
    if boundary:
        ax.axvline(boundary, color="#aaaaaa", linestyle="--",
                   linewidth=1.0, label=f"DQN→PPO (ep {boundary})")

    ax.set_xlabel("Episode (global)")
    ax.set_ylabel("Total Reward")
    ax.set_title("Dewey RL Tutor — DQN vs PPO Reward Comparison")
    ax.set_xlim(1, len(episode_log))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.legend(loc="lower right")
    fig.tight_layout()
    savefig(fig, "dqn_vs_ppo.png")


# ---------------------------------------------------------------------------
# Plot 3 — Skill gain bar chart per 100-episode block
# ---------------------------------------------------------------------------

def plot_skill_gain(metrics_tool, episode_log: list[dict]) -> None:
    """
    Average student skill gain broken into 100-episode blocks.

    Skill gain per session is the delta in the student's skill on the active
    topic compared to the previous session (LearningMetricsTool.log_session
    computes this automatically).  Averaging over 100-episode windows smooths
    episode-to-episode noise and reveals the learning trend over training.

    Bars are coloured by which agent was predominantly active in that block:
    blue if ≥50 % of block episodes ran under DQN, coral otherwise.
    """
    report = metrics_tool.get_report(STUDENT_ID)
    gain_history = report["skill_gain_history"]   # one float per session
    n_episodes   = len(gain_history)
    block_size   = 100

    # Build one bar per 100-episode block
    blocks, means, colours, labels = [], [], [], []

    for start in range(0, n_episodes, block_size):
        end   = min(start + block_size, n_episodes)
        block = gain_history[start:end]

        block_mean = float(np.mean(block))
        block_num  = start // block_size + 1
        block_label = f"{start + 1}–{end}"

        # Determine dominant agent in this block
        block_agents = [episode_log[i]["agent"] for i in range(start, end)]
        dqn_frac     = block_agents.count("DQN") / len(block_agents)
        colour       = C_DQN if dqn_frac >= 0.5 else C_PPO

        blocks.append(block_num)
        means.append(block_mean)
        colours.append(colour)
        labels.append(block_label)

    x = np.arange(len(blocks))

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(x, means, color=colours, width=0.6, edgecolor="white",
                  linewidth=0.8, zorder=3)

    # Value labels centred inside / above each bar
    for bar, val in zip(bars, means):
        v_offset = 0.0005 if val >= 0 else -0.0015
        va       = "bottom" if val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + v_offset,
            f"{val:+.4f}",
            ha="center", va=va, fontsize=9, color="#333333",
        )

    # Zero baseline
    ax.axhline(0, color="#888888", linewidth=0.9, zorder=2)

    # Legend patches
    ax.legend(
        handles=[
            mpatches.Patch(color=C_DQN, label="DQN-dominant block"),
            mpatches.Patch(color=C_PPO, label="PPO-dominant block"),
        ],
        loc="upper left",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_xlabel("Episode Block")
    ax.set_ylabel("Avg Skill Gain per Session")
    ax.set_title("Dewey RL Tutor — Student Skill Gain per 100-Episode Block")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    fig.tight_layout()
    savefig(fig, "skill_gain.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\nRunning training to collect episode logs...")
    orchestrator, metrics_tool = build_components()
    train(orchestrator, metrics_tool)

    episode_log = orchestrator.episode_log
    print(f"  Collected {len(episode_log)} episode logs.\n")

    print("Generating plots...")
    plot_learning_curve(episode_log)
    plot_dqn_vs_ppo(episode_log)
    plot_skill_gain(metrics_tool, episode_log)

    print("\nDone. All three plots written to visualizations/")
