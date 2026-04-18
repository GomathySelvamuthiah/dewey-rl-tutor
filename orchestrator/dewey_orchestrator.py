"""
Dewey Orchestrator — coordinates DQN and PPO agents over a shared environment.

WHY TWO AGENTS?
  DQN and PPO have complementary strengths during training:

  DQN (value-based, off-policy):
    - Learns efficiently from a replay buffer, so every transition is reused
      many times. Great for the early phase when the agent needs to explore
      broadly and fill a buffer with diverse experience.
    - Slower to reach a good policy but very sample-reusable.

  PPO (policy-gradient, on-policy):
    - Optimises the policy directly and tends to converge to smoother,
      better-calibrated behaviour once there is enough signal to learn from.
    - Needs a reasonable starting point — using it from step 0 on a random
      environment leads to noisy, high-variance gradient estimates.

  Strategy: run DQN for the first `dqn_steps` total environment steps
  (default 500) to bootstrap exploration and build a warm signal, then
  hand control to PPO for the remainder of training.

  Agent selection is locked at the START of each episode — no mid-episode
  switching — so that DQN's per-step updates and PPO's end-of-episode
  batch update each see a clean, coherent rollout.
"""

import logging
import torch
from typing import Optional

from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent

# ---------------------------------------------------------------------------
# Module-level logger — attach a handler in your training script if you want
# output to a file; the orchestrator itself stays handler-agnostic.
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


class DeweyOrchestrator:
    """
    Top-level coordinator that runs episodes and routes experience to the
    correct RL agent depending on how many environment steps have elapsed.

    Lifecycle per episode
    ─────────────────────
    1. Decide which agent is active based on total_steps vs. dqn_steps.
    2. Reset the environment; step through until done.
       • DQN path: select_action → step → store_transition → learn()
                   (online update after every single step)
       • PPO path: select_action → step → store_transition
                   (collect full episode, then learn() once at the end)
    3. Record the episode summary in episode_log.
    4. Return total episode reward to the caller.

    Attributes:
        env:           Gymnasium-compatible environment instance.
        dqn_agent:     Configured DQNAgent.
        ppo_agent:     Configured PPOAgent.
        dqn_steps:     Total environment steps to run under DQN before switching.
        total_steps:   Running count of environment steps across all episodes.
        episode_count: Number of completed episodes.
        episode_log:   List of per-episode summary dicts (see _log_episode).
    """

    def __init__(
        self,
        env,
        dqn_agent: DQNAgent,
        ppo_agent: PPOAgent,
        dqn_steps:    int  = 5000,
        metrics_tool        = None,
        student_id:   str  = "sim_student_01",
    ) -> None:
        """
        Initialise the orchestrator.

        Args:
            env:          A reset-able Gymnasium environment (e.g. StudentEnv).
            dqn_agent:    A fully configured DQNAgent instance.
            ppo_agent:    A fully configured PPOAgent instance.
            dqn_steps:    Total environment steps to run under DQN before switching.
            metrics_tool: Optional LearningMetricsTool. When provided, the
                          orchestrator reads its reports every 50 episodes to
                          adapt agent hyperparameters — closing the feedback loop
                          between measured student outcomes and agent behaviour.
            student_id:   Student ID passed to metrics_tool.get_report().
        """
        self.env          = env
        self.dqn_agent    = dqn_agent
        self.ppo_agent    = ppo_agent
        self.dqn_steps    = dqn_steps
        self.metrics_tool = metrics_tool
        self.student_id   = student_id

        self.total_steps:   int  = 0
        self.episode_count: int  = 0
        self.episode_log:   list = []

        logger.info(
            "DeweyOrchestrator ready. DQN phase: steps 0–%d. PPO phase: step %d+.",
            dqn_steps - 1,
            dqn_steps,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run_episode(self) -> float:
        """
        Execute one full episode with the currently active agent.

        The active agent is decided once at the start of the episode and
        does not change mid-episode, even if total_steps crosses dqn_steps
        during the run. This guarantees each agent sees a clean rollout.

        Returns:
            total_reward: Sum of all rewards collected during the episode.
        """
        # --- Decide which agent runs this episode ---
        # Lock the choice now so both DQN's per-step loop and PPO's
        # end-of-episode batch update work with consistent data.
        agent_name = "DQN" if self.total_steps < self.dqn_steps else "PPO"

        state, _ = self.env.reset()
        done         = False
        total_reward = 0.0
        episode_steps = 0

        # Collect losses/metrics during the episode for logging
        dqn_losses: list[float] = []
        episode_actions: list[int]   = []
        episode_rewards: list[float] = []

        # ----------------------------------------------------------------
        # Main step loop
        # ----------------------------------------------------------------
        while not done:
            if agent_name == "DQN":
                total_reward, done, state, dqn_losses, action, reward = self._dqn_step(
                    state, total_reward, dqn_losses
                )
            else:
                total_reward, done, state, action, reward = self._ppo_step(
                    state, total_reward
                )

            episode_actions.append(action)
            episode_rewards.append(reward)
            self.total_steps += 1
            episode_steps    += 1

        # ----------------------------------------------------------------
        # PPO batch update — runs once after the episode ends
        # ----------------------------------------------------------------
        ppo_metrics: Optional[dict] = None
        if agent_name == "PPO":
            # The episode always terminates (done=True) in StudentEnv, so
            # there is no future reward to bootstrap — last_value = 0.
            # For environments that can end mid-episode (truncation), you
            # would pass the critic's V(final_state) here instead.
            ppo_metrics = self.ppo_agent.learn(last_value=0.0, last_done=True)

        # ----------------------------------------------------------------
        # Logging
        # ----------------------------------------------------------------
        self.episode_count += 1
        self._log_episode(agent_name, episode_steps, total_reward, dqn_losses, ppo_metrics,
                          episode_actions, episode_rewards)

        # ----------------------------------------------------------------
        # Metrics-driven adaptation — every 50 episodes
        # ----------------------------------------------------------------
        self._maybe_adapt_agent()

        return total_reward

    def run(self, num_episodes: int) -> list[float]:
        """
        Convenience wrapper: run multiple episodes and return all rewards.

        Args:
            num_episodes: How many episodes to execute.

        Returns:
            List of per-episode total rewards, length num_episodes.
        """
        rewards = []
        for _ in range(num_episodes):
            rewards.append(self.run_episode())
        return rewards

    def active_agent_name(self) -> str:
        """Return 'DQN' or 'PPO' based on the current step count."""
        return "DQN" if self.total_steps < self.dqn_steps else "PPO"

    # ------------------------------------------------------------------
    # Per-step helpers (keep run_episode() readable)
    # ------------------------------------------------------------------

    def _dqn_step(
        self,
        state,
        total_reward: float,
        dqn_losses: list,
    ):
        """
        Execute one DQN step: select → act → store → learn.

        DQN is off-policy and updates after EVERY step using a random
        mini-batch from the replay buffer. This is safe because the replay
        buffer decouples data collection from data consumption.

        Returns updated (total_reward, done, next_state, dqn_losses, action, reward).
        """
        action = self.dqn_agent.select_action(state)

        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated

        self.dqn_agent.store_transition(state, action, reward, next_state, done)

        # learn() returns None until the replay buffer has enough samples
        loss = self.dqn_agent.learn()
        if loss is not None:
            dqn_losses.append(loss)

        return total_reward + reward, done, next_state, dqn_losses, action, reward

    def _ppo_step(self, state, total_reward: float):
        """
        Execute one PPO step: select → act → store (no learn yet).

        PPO is on-policy and collects a full rollout before updating.
        The learn() call happens once, after the episode loop exits.

        Returns updated (total_reward, done, next_state, action, reward).
        """
        action, log_prob, value = self.ppo_agent.select_action(state)

        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated

        self.ppo_agent.store_transition(state, action, log_prob, reward, value, done)

        return total_reward + reward, done, next_state, action, reward

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_episode(
        self,
        agent_name:      str,
        episode_steps:   int,
        total_reward:    float,
        dqn_losses:      list,
        ppo_metrics:     Optional[dict],
        episode_actions: list,
        episode_rewards: list,
    ) -> None:
        """
        Record an episode summary and emit a log line.

        The summary dict is appended to self.episode_log and can be consumed
        by training scripts to build learning curves (see experiments/).

        Args:
            agent_name:      'DQN' or 'PPO'.
            episode_steps:   Number of environment steps in this episode.
            total_reward:    Cumulative reward for the episode.
            dqn_losses:      List of per-step MSE losses (DQN episodes only).
            ppo_metrics:     Dict returned by PPOAgent.learn() (PPO episodes only).
            episode_actions: Ordered list of integer actions taken this episode.
            episode_rewards: Ordered list of float rewards received this episode.
        """
        summary: dict = {
            "episode":       self.episode_count,
            "agent":         agent_name,
            "steps":         episode_steps,
            "total_steps":   self.total_steps,
            "total_reward":  round(total_reward, 4),
            "actions":       episode_actions,
            "rewards":       episode_rewards,
        }

        if agent_name == "DQN":
            summary["epsilon"]   = round(self.dqn_agent.epsilon, 4)
            summary["mean_loss"] = round(sum(dqn_losses) / len(dqn_losses), 6) if dqn_losses else None

        elif agent_name == "PPO" and ppo_metrics:
            summary["policy_loss"] = round(ppo_metrics["policy_loss"], 6)
            summary["value_loss"]  = round(ppo_metrics["value_loss"],  6)
            summary["entropy"]     = round(ppo_metrics["entropy"],     6)

        self.episode_log.append(summary)

        # Human-readable log line — visible at INFO level
        if agent_name == "DQN":
            logger.info(
                "[Ep %4d | DQN | steps %4d | total_steps %6d] "
                "reward=%.2f  ε=%.4f  loss=%s",
                self.episode_count,
                episode_steps,
                self.total_steps,
                total_reward,
                summary["epsilon"],
                f"{summary['mean_loss']:.6f}" if summary["mean_loss"] is not None else "n/a",
            )
        else:
            logger.info(
                "[Ep %4d | PPO | steps %4d | total_steps %6d] "
                "reward=%.2f  π_loss=%.4f  v_loss=%.4f  H=%.4f",
                self.episode_count,
                episode_steps,
                self.total_steps,
                total_reward,
                summary.get("policy_loss", 0.0),
                summary.get("value_loss",  0.0),
                summary.get("entropy",     0.0),
            )

    # ------------------------------------------------------------------
    # Metrics-driven adaptation
    # ------------------------------------------------------------------

    def _maybe_adapt_agent(self) -> None:
        """
        Read the metrics report every 50 episodes and adjust PPO's entropy
        coefficient if the student is being over-challenged.

        FEEDBACK LOOP — why this matters:
          Normally the RL agent and the metrics tool operate independently:
          the agent collects rewards, the tool tracks skill gain.  This method
          closes the loop: measured student outcomes feed back into the agent's
          exploration behaviour, making the system self-correcting.

          Concretely: when recent skill gain is negative the metrics tool flags
          "over-challenging".  Reducing entropy_coef tightens the PPO policy
          distribution, making it less likely to speculatively pick hard actions
          and steering it back toward difficulty levels it knows succeed.
          The reduction is one-way and floored at 0.005 so the policy never
          becomes fully deterministic.
        """
        # Only act at 50-episode boundaries and when a metrics tool is wired in
        if self.metrics_tool is None or self.episode_count % 50 != 0:
            return

        try:
            report = self.metrics_tool.get_report(self.student_id)
        except KeyError:
            return  # fewer than 3 sessions logged — not enough data yet

        recommendation = report["recommendation"]

        if "over-challenging" in recommendation and self.ppo_agent.entropy_coef > 0.005:
            old_coef = self.ppo_agent.entropy_coef
            self.ppo_agent.entropy_coef = 0.005
            logger.info(
                "[Ep %d] Metrics feedback: over-challenging detected. "
                "PPO entropy_coef %.4f → %.4f.",
                self.episode_count, old_coef, self.ppo_agent.entropy_coef,
            )

    # ------------------------------------------------------------------
    # Convenience accessors for training scripts
    # ------------------------------------------------------------------

    def dqn_episode_logs(self) -> list[dict]:
        """Return only the episode summaries from the DQN phase."""
        return [e for e in self.episode_log if e["agent"] == "DQN"]

    def ppo_episode_logs(self) -> list[dict]:
        """Return only the episode summaries from the PPO phase."""
        return [e for e in self.episode_log if e["agent"] == "PPO"]

    def reward_history(self) -> list[float]:
        """Return total rewards for every episode in order."""
        return [e["total_reward"] for e in self.episode_log]
