import numpy as np
import gymnasium as gym
from gymnasium import spaces


class StudentEnv(gym.Env):
    """
    Simulated student environment for RL-based adaptive tutoring.

    The environment models a student answering questions across multiple topics.
    The RL agent acts as the tutor, selecting question difficulty or switching
    topics to maximise student learning over an episode.

    Observation space — 4 continuous values, all normalised to [0, 1]:
        skill_level          Current mastery of the active topic.
        recent_accuracy      Fraction of last `accuracy_window` questions answered correctly.
        attempts_normalized  Steps taken so far divided by max_steps.
        topic_id_normalized  Active topic index divided by (num_topics - 1).

    Action space — Discrete(4):
        0  easy         Present an easy question   (difficulty = 0.2).
        1  medium       Present a medium question  (difficulty = 0.5).
        2  hard         Present a hard question    (difficulty = 0.8).
        3  switch_topic Move to the next topic; no question is asked this step.

    Reward:
        For question actions the reward is:
            base_reward + zpd_bonus
        where base_reward = +1.0 on a correct answer, -0.2 on an incorrect one,
        and zpd_bonus is a Gaussian that peaks when the chosen difficulty sits
        just above the student's current skill (Zone of Proximal Development).
        Switching topics incurs a small penalty (-0.1) to discourage idle switching.

    Episode:
        Terminates after max_steps (default 100) steps.
    """

    metadata = {"render_modes": []}

    # Difficulty values associated with each question action
    DIFFICULTY_MAP = {0: 0.2, 1: 0.5, 2: 0.8}

    # ZPD parameters: optimal difficulty = skill + ZPD_OFFSET
    # ZPD_SIGMA controls how sharply the bonus falls off away from the optimum
    ZPD_OFFSET = 0.15
    ZPD_SIGMA = 0.20

    def __init__(
        self,
        num_topics: int = 5,
        max_steps: int = 100,
        accuracy_window: int = 10,
        seed: int = None,
    ):
        """
        Initialise the StudentEnv.

        Args:
            num_topics:       Number of distinct topics available (default 5).
            max_steps:        Steps per episode before termination (default 100).
            accuracy_window:  Rolling window size used for recent_accuracy (default 10).
            seed:             Optional RNG seed for reproducibility.
        """
        super().__init__()

        self.num_topics = num_topics
        self.max_steps = max_steps
        self.accuracy_window = accuracy_window

        # Four continuous features, each clipped to [0, 1]
        self.observation_space = spaces.Box(
            low=np.zeros(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32,
        )

        # 0=easy, 1=medium, 2=hard, 3=switch_topic
        self.action_space = spaces.Discrete(4)

        self.np_random = np.random.default_rng(seed)

        # These are set properly in reset(); declared here for IDE awareness
        self._skill_levels: np.ndarray = np.zeros(num_topics, dtype=np.float32)
        self._current_topic: int = 0
        self._step_count: int = 0
        self._recent_answers: list[int] = []

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, *, seed: int = None, options: dict = None):
        """
        Reset the environment to a fresh initial state.

        Each topic is assigned a random starting skill drawn from U(0.1, 0.5)
        to reflect that a real student has partial prior knowledge.

        Args:
            seed:    Optional seed to re-seed the internal RNG.
            options: Unused; present for Gymnasium API compliance.

        Returns:
            observation: Initial state vector, np.ndarray of shape (4,).
            info:        Empty auxiliary dict.
        """
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        self._skill_levels = self.np_random.uniform(
            0.1, 0.5, size=self.num_topics
        ).astype(np.float32)
        self._current_topic = 0
        self._step_count = 0
        self._recent_answers = []

        return self._get_obs(), {}

    def step(self, action: int):
        """
        Advance the environment by one tutoring step.

        Args:
            action: Integer in {0, 1, 2, 3}.
                    0=easy, 1=medium, 2=hard, 3=switch_topic.

        Returns:
            observation: New state vector, np.ndarray of shape (4,).
            reward:      Float reward for this step.
            terminated:  True when max_steps is reached.
            truncated:   Always False (termination is the only episode end).
            info:        Diagnostic dict; keys vary by action type — see
                         _ask_question and _switch_topic for details.
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self._step_count += 1

        if action == 3:
            reward, info = self._switch_topic()
        else:
            reward, info = self._ask_question(action)

        terminated = self._step_count >= self.max_steps
        return self._get_obs(), reward, terminated, False, info

    def render(self):
        """Rendering is not implemented for this environment."""
        pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """
        Construct the observation vector from the current environment state.

        Returns:
            np.ndarray of shape (4,) with dtype float32, values in [0, 1].
        """
        skill = float(self._skill_levels[self._current_topic])

        # Default to 0.5 before any answers exist (neutral prior)
        recent_acc = float(np.mean(self._recent_answers)) if self._recent_answers else 0.5

        attempts_norm = self._step_count / self.max_steps
        topic_norm = self._current_topic / max(self.num_topics - 1, 1)

        return np.array([skill, recent_acc, attempts_norm, topic_norm], dtype=np.float32)

    def _ask_question(self, action: int) -> tuple[float, dict]:
        """
        Simulate presenting one question of the chosen difficulty level.

        Correctness probability follows a logistic Item-Response Theory (IRT)
        model: p(correct) = sigmoid(steepness * (skill - difficulty)).
        This means a student with high skill finds easy questions trivial
        (p ≈ 1) and hard questions challenging but feasible (p < 0.5).

        Reward composition:
            base_reward  +1.0 for correct, -0.2 for incorrect.
                         The small negative nudges the agent away from
                         persistently frustrating the student.
            zpd_bonus    Gaussian bonus peaking when difficulty equals
                         skill + ZPD_OFFSET (~0.15 above current ability).
                         This incentivises the agent to stay in the Zone of
                         Proximal Development — neither too easy nor too hard.

        Skill dynamics:
            Correct answers increase skill by 0.02 (learning effect).
            Incorrect answers decrease skill by 0.01 (discouragement effect).
            Skill is clamped to [0, 1].

        Args:
            action: 0=easy (diff 0.2), 1=medium (diff 0.5), 2=hard (diff 0.8).

        Returns:
            reward: Combined float reward (base + ZPD bonus).
            info:   Dict with keys:
                        correct     — whether the student answered correctly.
                        difficulty  — the float difficulty of the question.
                        zpd_bonus   — the Gaussian ZPD bonus awarded.
                        skill_level — updated skill after this step.
        """
        difficulty = self.DIFFICULTY_MAP[action]
        skill = float(self._skill_levels[self._current_topic])

        # Logistic IRT: steepness=5 gives a moderately sharp sigmoid
        steepness = 5.0
        p_correct = 1.0 / (1.0 + np.exp(-steepness * (skill - difficulty)))
        correct = int(self.np_random.random() < p_correct)

        # Maintain a rolling window of recent answer outcomes (0 or 1)
        self._recent_answers.append(correct)
        if len(self._recent_answers) > self.accuracy_window:
            self._recent_answers.pop(0)

        # Base reward: positive for success, slight penalty for failure
        base_reward = 1.0 if correct else -0.2

        # ZPD bonus: bell curve rewarding difficulty just above skill level
        zpd_target = skill + self.ZPD_OFFSET
        zpd_bonus = float(
            np.exp(-((difficulty - zpd_target) ** 2) / (2 * self.ZPD_SIGMA ** 2))
        )

        reward = base_reward + zpd_bonus

        # Update skill: learn from success, minor setback from failure
        delta = 0.02 if correct else -0.01
        self._skill_levels[self._current_topic] = float(
            np.clip(skill + delta, 0.0, 1.0)
        )

        return float(reward), {
            "correct": bool(correct),
            "difficulty": difficulty,
            "zpd_bonus": zpd_bonus,
            "skill_level": float(self._skill_levels[self._current_topic]),
        }

    def _switch_topic(self) -> tuple[float, dict]:
        """
        Advance to the next topic in a cyclic order.

        The recent-accuracy window is cleared on switch because past
        performance on the previous topic is irrelevant to the new one.
        A small time-cost penalty discourages the agent from switching
        topics excessively instead of teaching.

        Returns:
            reward: -0.1 time-cost penalty.
            info:   Dict with key new_topic (int index of active topic).
        """
        self._current_topic = (self._current_topic + 1) % self.num_topics

        # Reset accuracy window — prior topic's history doesn't apply here
        self._recent_answers = []

        return -0.1, {"new_topic": self._current_topic}
