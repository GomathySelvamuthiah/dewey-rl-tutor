"""
Random baseline agent for the Dewey adaptive tutoring system.

A RandomAgent selects actions uniformly at random, ignoring the state
entirely. It serves as a performance floor: any trained RL agent should
comfortably exceed the random baseline. If it does not, the reward signal,
environment, or training loop likely has a bug.
"""

import random


class RandomAgent:
    """
    Baseline agent that chooses actions uniformly at random.

    The interface intentionally mirrors DQNAgent and PPOAgent so it can be
    dropped into any training loop or evaluation harness without changes.

    Attributes:
        action_dim: Number of discrete actions available in the environment.
    """

    def __init__(self, action_dim: int) -> None:
        """
        Args:
            action_dim: Number of discrete actions (e.g. 4 for StudentEnv).
        """
        self.action_dim = action_dim

    def select_action(self, state) -> int:
        """
        Return a uniformly random action, ignoring the state.

        Args:
            state: Current environment observation (unused).

        Returns:
            Integer action index sampled uniformly from [0, action_dim).
        """
        return random.randrange(self.action_dim)
