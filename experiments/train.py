"""
Training script for the Dewey RL adaptive tutoring system.

Runs 500 episodes with DeweyOrchestrator:
  - DQN handles the first 500 environment steps  (~5 episodes at max_steps=100)
  - PPO handles the remaining episodes

Progress is printed every 50 episodes. After training, two plots are written
to visualizations/:
  learning_curve.png   — all episode rewards + 20-ep rolling average
  agent_comparison.png — DQN and PPO phases plotted side by side
"""

import sys
import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display required
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Path setup — add the project root so all sibling packages resolve correctly
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from environment.student_env import StudentEnv
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from orchestrator.dewey_orchestrator import DeweyOrchestrator
from tools.custom_metrics_tool import LearningMetricsTool

# ---------------------------------------------------------------------------
# Logging — orchestrator and agents emit INFO-level lines here
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,          # suppress per-step chatter by default
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dewey.train")
log.setLevel(logging.INFO)          # this script's own messages stay visible

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_EPISODES   = 500
DQN_STEPS      = 500    # env steps before handing off to PPO
PRINT_EVERY    = 50     # progress-print interval in episodes
ROLLING_WINDOW = 20     # rolling-average width for the learning curve plot
STUDENT_ID     = "sim_student_01"

VIZ_DIR = ROOT / "visualizations"
VIZ_DIR.mkdir(exist_ok=True)

STATE_DIM  = 4   # [skill_level, recent_accuracy, attempts_norm, topic_id_norm]
ACTION_DIM = 4   # easy | medium | hard | switch_topic


# ---------------------------------------------------------------------------
# Component factory
# ---------------------------------------------------------------------------

def build_components():
    """
    Instantiate and wire together all system components.

    Keeping construction in one place makes it easy to swap hyperparameters
    without hunting through the training loop.

    Returns:
        orchestrator:  Configured DeweyOrchestrator ready to run episodes.
        metrics_tool:  LearningMetricsTool for post-episode reporting.
    """
    env = StudentEnv(num_topics=5, max_steps=100, seed=42)

    dqn_agent = DQNAgent(
        state_dim        = STATE_DIM,
        action_dim       = ACTION_DIM,
        hidden_dim       = 128,
        lr               = 1e-3,
        gamma            = 0.99,
        epsilon_start    = 1.0,
        epsilon_end      = 0.05,
        epsilon_decay    = 0.995,
        buffer_capacity  = 10_000,
        batch_size       = 64,
        target_update_freq = 100,
    )

    ppo_agent = PPOAgent(
        state_dim       = STATE_DIM,
        action_dim      = ACTION_DIM,
        hidden_dim      = 64,
        lr              = 3e-4,
        gamma           = 0.99,
        gae_lambda      = 0.95,
        clip_eps        = 0.2,
        value_loss_coef = 0.5,
        entropy_coef    = 0.01,
        update_epochs   = 3,
    )

    orchestrator = DeweyOrchestrator(
        env        = env,
        dqn_agent  = dqn_agent,
        ppo_agent  = ppo_agent,
        dqn_steps  = DQN_STEPS,
    )

    metrics_tool = LearningMetricsTool()

    return orchestrator, metrics_tool


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(orchestrator: DeweyOrchestrator, metrics_tool: LearningMetricsTool) -> list[dict]:
    """
    Run NUM_EPISODES training episodes and print a progress summary every
    PRINT_EVERY episodes.

    The orchestrator decides internally which agent is active; we just call
    run_episode() and collect the results.

    Args:
        orchestrator: Configured DeweyOrchestrator.
        metrics_tool: Tool to log per-episode session data.

    Returns:
        episode_log: The orchestrator's full episode log list (one dict per episode).
    """
    log.info(
        "Starting training — %d episodes, DQN for first %d env steps, then PPO.",
        NUM_EPISODES, DQN_STEPS,
    )
    print(f"\n{'='*65}")
    print(f"  Dewey RL Tutor — Training ({NUM_EPISODES} episodes)")
    print(f"  DQN phase: env steps 0–{DQN_STEPS-1}")
    print(f"  PPO phase: env steps {DQN_STEPS}+")
    print(f"{'='*65}\n")

    # Sliding window of rewards used only for the progress print
    window_rewards: list[float] = []

    for ep in range(1, NUM_EPISODES + 1):
        # Snapshot the active agent name BEFORE the episode runs so the
        # label matches the agent that actually collected the experience
        agent_before = orchestrator.active_agent_name()

        reward = orchestrator.run_episode()

        window_rewards.append(reward)
        if len(window_rewards) > PRINT_EVERY:
            window_rewards.pop(0)

        # Log to the metrics tool using per-step data now stored in episode_log
        last_log    = orchestrator.episode_log[-1]
        env_state   = orchestrator.env
        final_skill = float(env_state._skill_levels[env_state._current_topic])
        metrics_tool.log_session(
            student_id  = STUDENT_ID,
            actions     = last_log["actions"],
            rewards     = last_log["rewards"],
            final_skill = final_skill,
        )

        # Progress print every PRINT_EVERY episodes
        if ep % PRINT_EVERY == 0:
            avg_reward   = sum(window_rewards) / len(window_rewards)
            # After the episode the active agent may have just switched,
            # so we report the agent that ran this specific episode
            print(
                f"  Episode {ep:>4}/{NUM_EPISODES}"
                f"  |  agent={agent_before:<3}"
                f"  |  avg_reward (last {PRINT_EVERY} ep) = {avg_reward:+7.3f}"
                f"  |  total_steps = {orchestrator.total_steps:>6}"
            )

    print()
    log.info("Training complete — total env steps: %d", orchestrator.total_steps)
    return orchestrator.episode_log


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _rolling_average(values: list[float], window: int) -> list[float]:
    """
    Compute a causal rolling average with min_periods=1.

    The first (window-1) values use however many samples are available,
    so the curve starts immediately without a leading NaN region.

    Args:
        values: Sequence of scalar values.
        window: Rolling window width.

    Returns:
        List of the same length as values.
    """
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(float(np.mean(values[start : i + 1])))
    return out


def _phase_boundary(episode_log: list[dict]) -> int | None:
    """Return the first episode index (1-based) where the PPO phase begins."""
    for i, entry in enumerate(episode_log):
        if entry["agent"] == "PPO":
            return i + 1       # episode numbers are 1-based
    return None


def plot_learning_curve(episode_log: list[dict]) -> None:
    """
    Plot 1 — raw episode rewards with a rolling average overlay.

    A vertical dashed line marks the DQN→PPO transition so it is easy to
    see how reward behaviour changes when the agent switches.

    Output: visualizations/learning_curve.png
    """
    rewards  = [e["total_reward"] for e in episode_log]
    episodes = list(range(1, len(rewards) + 1))
    rolling  = _rolling_average(rewards, ROLLING_WINDOW)
    boundary = _phase_boundary(episode_log)

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        episodes, rewards,
        alpha=0.25, color="steelblue", linewidth=0.9,
        label="Episode reward",
    )
    ax.plot(
        episodes, rolling,
        color="steelblue", linewidth=2.2,
        label=f"{ROLLING_WINDOW}-episode rolling average",
    )

    if boundary is not None:
        ax.axvline(
            x=boundary, color="crimson",
            linestyle="--", linewidth=1.4,
            label=f"DQN → PPO (episode {boundary})",
        )
        # Shade the two phases with very light backgrounds
        ax.axvspan(1, boundary - 0.5, alpha=0.04, color="darkorange", label="DQN phase")
        ax.axvspan(boundary - 0.5, len(rewards), alpha=0.04, color="seagreen", label="PPO phase")

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward", fontsize=12)
    ax.set_title("Dewey RL Tutor — Learning Curve (500 Episodes)", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = VIZ_DIR / "learning_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_agent_comparison(episode_log: list[dict]) -> None:
    """
    Plot 2 — DQN and PPO episode rewards on separate subplots.

    Each subplot shows the raw rewards (transparent) and a rolling average
    (solid) for that agent's phase only. Episode numbers on the x-axis are
    relative to each agent's phase start so both axes are easy to read.

    Output: visualizations/agent_comparison.png
    """
    dqn_logs = [e for e in episode_log if e["agent"] == "DQN"]
    ppo_logs = [e for e in episode_log if e["agent"] == "PPO"]

    fig, (ax_dqn, ax_ppo) = plt.subplots(1, 2, figsize=(15, 5))

    phase_configs = [
        (ax_dqn, dqn_logs, "darkorange", "DQN"),
        (ax_ppo, ppo_logs, "seagreen",   "PPO"),
    ]

    for ax, logs, colour, label in phase_configs:
        if not logs:
            ax.text(0.5, 0.5, "No data collected", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, color="grey")
            ax.set_title(f"{label} Phase", fontsize=13)
            continue

        rewards  = [e["total_reward"] for e in logs]
        episodes = list(range(1, len(rewards) + 1))
        # Use a smaller window if this phase has fewer than ROLLING_WINDOW episodes
        window  = min(ROLLING_WINDOW, max(len(rewards) // 5, 1))
        rolling = _rolling_average(rewards, window)

        ax.plot(
            episodes, rewards,
            alpha=0.25, color=colour, linewidth=0.9,
            label="Episode reward",
        )
        ax.plot(
            episodes, rolling,
            color=colour, linewidth=2.2,
            label=f"{window}-episode rolling avg",
        )

        # Annotate max reward
        best_ep  = int(np.argmax(rewards)) + 1
        best_val = max(rewards)
        ax.annotate(
            f"best: {best_val:.1f}",
            xy=(best_ep, best_val),
            xytext=(best_ep + max(len(rewards) * 0.03, 1), best_val),
            fontsize=9, color=colour,
            arrowprops=dict(arrowstyle="->", color=colour, lw=1.0),
        )

        ax.set_xlabel(f"Episode within {label} phase", fontsize=11)
        ax.set_ylabel("Total Reward", fontsize=11)
        ax.set_title(f"{label} Phase — {len(logs)} episodes", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.25)

    fig.suptitle("Dewey RL Tutor — DQN vs PPO Agent Comparison", fontsize=14, y=1.01)
    fig.tight_layout()

    path = VIZ_DIR / "agent_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_summary(orchestrator: DeweyOrchestrator, metrics_tool: LearningMetricsTool) -> None:
    """Print a concise end-of-training summary to stdout."""
    episode_log = orchestrator.episode_log
    all_rewards = [e["total_reward"] for e in episode_log]
    dqn_rewards = [e["total_reward"] for e in episode_log if e["agent"] == "DQN"]
    ppo_rewards = [e["total_reward"] for e in episode_log if e["agent"] == "PPO"]

    # Fetch the student report from the metrics tool
    try:
        report = metrics_tool.get_report(STUDENT_ID)
        recommendation = report["recommendation"]
    except KeyError:
        recommendation = "No sessions logged."

    print(f"\n{'='*65}")
    print("  TRAINING SUMMARY")
    print(f"{'='*65}")
    print(f"  Total episodes       : {NUM_EPISODES}")
    print(f"  Total env steps      : {orchestrator.total_steps}")
    print()
    print(f"  DQN phase  ({len(dqn_rewards):>3} ep)  |  avg reward : {np.mean(dqn_rewards):+.3f}"
          if dqn_rewards else "  DQN phase  (  0 ep)  |  no data")
    print(f"  PPO phase  ({len(ppo_rewards):>3} ep)  |  avg reward : {np.mean(ppo_rewards):+.3f}"
          if ppo_rewards else "  PPO phase  (  0 ep)  |  no data")
    print()
    print(f"  Overall avg reward   : {np.mean(all_rewards):+.3f}")
    print(f"  Best episode reward  : {max(all_rewards):+.3f}")
    print(f"  Worst episode reward : {min(all_rewards):+.3f}")
    print()
    print(f"  Metrics recommendation:")
    # Wrap long recommendation text at 60 chars
    words, line = recommendation.split(), ""
    for word in words:
        if len(line) + len(word) + 1 > 58:
            print(f"    {line}")
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        print(f"    {line}")
    print(f"{'='*65}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    orchestrator, metrics_tool = build_components()

    episode_log = train(orchestrator, metrics_tool)

    print("\nSaving plots...")
    plot_learning_curve(episode_log)
    plot_agent_comparison(episode_log)

    print_summary(orchestrator, metrics_tool)
