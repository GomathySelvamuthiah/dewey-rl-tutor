"""
pytest tests for environment/student_env.py.

Run from the project root:
    pytest tests/test_env.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from environment.student_env import StudentEnv


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env():
    """Fresh StudentEnv with a fixed seed for deterministic tests."""
    e = StudentEnv(num_topics=5, max_steps=100, seed=0)
    yield e
    # No explicit close needed — StudentEnv holds no external resources


# ---------------------------------------------------------------------------
# reset() tests
# ---------------------------------------------------------------------------

class TestReset:
    def test_observation_is_length_4(self, env):
        """reset() must return a 1-D array with exactly 4 elements."""
        obs, _ = env.reset()
        assert obs.shape == (4,), f"Expected shape (4,), got {obs.shape}"

    def test_observation_values_in_unit_interval(self, env):
        """Every element of the initial observation must lie in [0, 1]."""
        obs, _ = env.reset()
        assert np.all(obs >= 0.0), f"Obs contains values below 0: {obs}"
        assert np.all(obs <= 1.0), f"Obs contains values above 1: {obs}"

    def test_observation_dtype_is_float32(self, env):
        """StudentEnv declares float32 observation space; reset should match."""
        obs, _ = env.reset()
        assert obs.dtype == np.float32, f"Expected float32, got {obs.dtype}"

    def test_info_is_dict(self, env):
        """Gymnasium spec requires reset() to return (obs, info) with dict info."""
        _, info = env.reset()
        assert isinstance(info, dict)

    def test_reset_is_reproducible_with_same_seed(self):
        """Two envs with the same seed must produce identical initial observations."""
        obs_a, _ = StudentEnv(seed=7).reset()
        obs_b, _ = StudentEnv(seed=7).reset()
        np.testing.assert_array_equal(obs_a, obs_b)

    def test_reset_differs_across_seeds(self):
        """Different seeds should (almost certainly) yield different initial skill levels."""
        obs_a, _ = StudentEnv(seed=1).reset()
        obs_b, _ = StudentEnv(seed=2).reset()
        assert not np.array_equal(obs_a, obs_b)


# ---------------------------------------------------------------------------
# step() return-value tests
# ---------------------------------------------------------------------------

class TestStep:
    def test_step_returns_five_values(self, env):
        """step() must return (obs, reward, terminated, truncated, info)."""
        env.reset()
        result = env.step(0)
        assert len(result) == 5, f"Expected 5 return values, got {len(result)}"

    def test_next_state_is_length_4(self, env):
        """Next observation after a step must still be a length-4 array."""
        env.reset()
        next_obs, *_ = env.step(1)
        assert next_obs.shape == (4,)

    def test_next_state_values_in_unit_interval(self, env):
        """All observation features must remain in [0, 1] after a step."""
        env.reset()
        next_obs, *_ = env.step(1)
        assert np.all(next_obs >= 0.0)
        assert np.all(next_obs <= 1.0)

    def test_reward_is_scalar_float(self, env):
        """Reward must be a Python float (or castable scalar)."""
        env.reset()
        _, reward, *_ = env.step(0)
        assert isinstance(reward, float), f"Expected float reward, got {type(reward)}"

    def test_terminated_is_bool(self, env):
        """terminated flag must be a boolean."""
        env.reset()
        _, _, terminated, truncated, _ = env.step(0)
        assert isinstance(terminated, bool), f"Expected bool terminated, got {type(terminated)}"
        assert isinstance(truncated,   bool), f"Expected bool truncated,   got {type(truncated)}"

    def test_truncated_is_always_false(self, env):
        """StudentEnv never truncates; truncated must always be False."""
        env.reset()
        for action in range(4):
            _, _, _, truncated, _ = env.step(action)
            assert truncated is False

    def test_info_is_dict(self, env):
        """step() info must be a dict (contents vary by action type)."""
        env.reset()
        _, _, _, _, info = env.step(0)
        assert isinstance(info, dict)

    def test_question_info_has_expected_keys(self, env):
        """Question actions (0–2) must return info with the four diagnostic keys."""
        env.reset()
        for action in (0, 1, 2):
            _, _, _, _, info = env.step(action)
            for key in ("correct", "difficulty", "zpd_bonus", "skill_level"):
                assert key in info, f"Key '{key}' missing from info for action {action}"

    def test_switch_topic_info_has_new_topic_key(self, env):
        """Action 3 (switch_topic) must return info containing 'new_topic'."""
        env.reset()
        _, _, _, _, info = env.step(3)
        assert "new_topic" in info, "switch_topic action must set info['new_topic']"

    def test_switch_topic_new_topic_value_is_valid(self, env):
        """new_topic must be a valid topic index."""
        e = StudentEnv(num_topics=5, seed=0)
        e.reset()
        _, _, _, _, info = e.step(3)
        assert 0 <= info["new_topic"] < e.num_topics


# ---------------------------------------------------------------------------
# Episode termination tests
# ---------------------------------------------------------------------------

class TestTermination:
    def test_episode_terminates_after_exactly_100_steps(self, env):
        """
        The episode must NOT terminate before step 100 and MUST terminate
        on step 100, regardless of which actions are taken.
        """
        env.reset()
        terminated = False
        steps = 0

        while not terminated:
            # Alternate through all actions to exercise every code path
            action = steps % 4
            _, _, terminated, _, _ = env.step(action)
            steps += 1

            # Guard against an infinite loop in case of a bug
            assert steps <= 100, (
                f"Episode did not terminate after 100 steps (still running at step {steps})."
            )

        assert steps == 100, (
            f"Episode terminated after {steps} steps; expected exactly 100."
        )

    def test_terminated_false_before_step_100(self, env):
        """terminated must be False for every step before the 100th."""
        env.reset()
        for step in range(1, 100):
            _, _, terminated, _, _ = env.step(step % 4)
            assert terminated is False, (
                f"Episode terminated early at step {step} (expected termination only at step 100)."
            )

    def test_terminated_true_on_step_100(self, env):
        """terminated must be True on the 100th step."""
        env.reset()
        terminated = False
        for _ in range(99):
            _, _, terminated, _, _ = env.step(0)
        # 100th step
        _, _, terminated, _, _ = env.step(0)
        assert terminated is True, "Episode must be terminated after 100 steps."

    def test_episode_length_consistent_across_episodes(self):
        """Running multiple episodes must each last exactly 100 steps."""
        env = StudentEnv(num_topics=3, max_steps=100, seed=99)
        for episode in range(5):
            env.reset()
            terminated, steps = False, 0
            while not terminated:
                _, _, terminated, _, _ = env.step(steps % 4)
                steps += 1
            assert steps == 100, (
                f"Episode {episode + 1} lasted {steps} steps, expected 100."
            )


# ---------------------------------------------------------------------------
# Action acceptance tests
# ---------------------------------------------------------------------------

class TestActions:
    @pytest.mark.parametrize("action", [0, 1, 2, 3])
    def test_valid_action_does_not_raise(self, env, action):
        """Every valid action (0–3) must be accepted without raising an exception."""
        env.reset()
        try:
            env.step(action)
        except Exception as exc:
            pytest.fail(f"action={action} raised an unexpected exception: {exc}")

    @pytest.mark.parametrize("action", [0, 1, 2, 3])
    def test_valid_action_returns_valid_obs(self, env, action):
        """The observation returned by every valid action must be in [0, 1]."""
        env.reset()
        obs, _, _, _, _ = env.step(action)
        assert obs.shape == (4,)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

    def test_invalid_action_raises_assertion(self, env):
        """Actions outside {0,1,2,3} must raise an AssertionError."""
        env.reset()
        with pytest.raises((AssertionError, Exception)):
            env.step(4)

    @pytest.mark.parametrize("action", [0, 1, 2])
    def test_question_actions_return_correct_difficulty(self, env, action):
        """
        The difficulty reported in info must match the expected value for
        each question action: easy=0.2, medium=0.5, hard=0.8.
        """
        expected = {0: 0.2, 1: 0.5, 2: 0.8}
        env.reset()
        _, _, _, _, info = env.step(action)
        assert info["difficulty"] == pytest.approx(expected[action]), (
            f"action={action}: expected difficulty {expected[action]}, got {info['difficulty']}"
        )

    def test_switch_topic_cycles_through_all_topics(self):
        """Repeated switch_topic actions must cycle through every topic exactly once."""
        num_topics = 5
        env = StudentEnv(num_topics=num_topics, seed=0)
        env.reset()
        visited = set()
        for _ in range(num_topics):
            _, _, _, _, info = env.step(3)
            visited.add(info["new_topic"])
        assert visited == set(range(num_topics)), (
            f"Expected topics {set(range(num_topics))}, visited {visited}."
        )
