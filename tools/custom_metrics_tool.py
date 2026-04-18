"""
Custom metrics tool for tracking student learning progress across RL training sessions.

Each call to log_session() records one episode's worth of tutoring data for a
given student. get_report() aggregates those sessions into a human-readable
performance summary and a data-driven recommendation for the tutor agent.
"""

import datetime
from collections import defaultdict
from typing import Any


# Action index → human-readable label (matches StudentEnv action space)
_ACTION_LABELS = {0: "easy", 1: "medium", 2: "hard", 3: "switch_topic"}


class LearningMetricsTool:
    """
    Lightweight in-memory store for per-student tutoring session metrics.

    Each student is identified by a string student_id. Sessions are appended
    in chronological order; skill gain is computed relative to the previous
    session's final skill (or 0.0 for the very first session).

    Typical usage
    ─────────────
        tool = LearningMetricsTool()
        tool.log_session("alice", actions=[1,1,2,1], rewards=[1.2,0.9,1.5,1.1],
                         final_skill=0.42)
        report = tool.get_report("alice")
    """

    def __init__(self) -> None:
        # student_id → ordered list of session record dicts
        self._sessions: dict[str, list[dict]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_session(
        self,
        student_id:  str,
        actions:     list[int],
        rewards:     list[float],
        final_skill: float,
    ) -> dict:
        """
        Record one completed tutoring episode for a student.

        Skill gain is computed as the delta between this session's final_skill
        and the previous session's final_skill (0.0 baseline for session 1).
        This captures whether the agent's chosen difficulty sequence actually
        moved the needle on the student's mastery.

        Args:
            student_id:  Unique identifier for the student (string).
            actions:     Ordered list of integer actions taken during the episode.
                         0=easy, 1=medium, 2=hard, 3=switch_topic.
            rewards:     Ordered list of scalar rewards received (same length as actions).
            final_skill: Student's skill level at the end of the episode, in [0, 1].

        Returns:
            The session record dict that was stored, useful for immediate inspection.

        Raises:
            ValueError: If actions and rewards have different lengths, or if
                        final_skill is outside [0, 1].
        """
        if len(actions) != len(rewards):
            raise ValueError(
                f"actions and rewards must have the same length "
                f"(got {len(actions)} and {len(rewards)})."
            )
        if not (0.0 <= final_skill <= 1.0):
            raise ValueError(f"final_skill must be in [0, 1]; got {final_skill}.")

        prior_sessions = self._sessions[student_id]

        # Skill gain = improvement since the last recorded session
        prev_skill = prior_sessions[-1]["final_skill"] if prior_sessions else 0.0
        skill_gain = round(final_skill - prev_skill, 6)

        # Count how often the agent chose each action type
        action_counts: dict[str, int] = {label: 0 for label in _ACTION_LABELS.values()}
        for a in actions:
            label = _ACTION_LABELS.get(a, f"unknown_{a}")
            action_counts[label] = action_counts.get(label, 0) + 1

        record: dict[str, Any] = {
            "session_id":          len(prior_sessions) + 1,
            "timestamp":           datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "actions":             list(actions),
            "rewards":             list(rewards),
            "total_reward":        round(sum(rewards), 4),
            "mean_reward":         round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
            "final_skill":         round(final_skill, 6),
            "skill_gain":          skill_gain,
            "action_distribution": action_counts,
            "episode_length":      len(actions),
        }

        self._sessions[student_id].append(record)
        return record

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_report(self, student_id: str) -> dict:
        """
        Aggregate all logged sessions for a student into a performance report.

        Metrics
        ───────
        sessions_completed    Total number of episodes logged for this student.
        avg_skill_gain        Mean per-session skill delta across all sessions.
                              Positive → the agent is successfully teaching;
                              negative → the student is regressing (too many
                              hard questions, or too many incorrect answers).
        best_session_reward   Highest total reward achieved in a single session.
                              A proxy for the episode where the agent's difficulty
                              choices best matched the student's ZPD.
        recommendation        A plain-English suggestion derived from the metrics,
                              intended for the developer or curriculum designer.

        Args:
            student_id: The student whose sessions should be aggregated.

        Returns:
            Dict with keys: student_id, sessions_completed, avg_skill_gain,
            best_session_reward, recommendation, and supporting detail fields.

        Raises:
            KeyError: If no sessions have been logged for student_id.
        """
        sessions = self._sessions.get(student_id)
        if not sessions:
            raise KeyError(f"No sessions found for student '{student_id}'.")

        sessions_completed  = len(sessions)
        skill_gains         = [s["skill_gain"]    for s in sessions]
        total_rewards       = [s["total_reward"]  for s in sessions]
        avg_skill_gain      = round(sum(skill_gains)   / sessions_completed, 6)
        best_session_reward = round(max(total_rewards), 4)
        latest_skill        = sessions[-1]["final_skill"]

        # Aggregate action distribution across all sessions
        agg_actions: dict[str, int] = {label: 0 for label in _ACTION_LABELS.values()}
        for s in sessions:
            for label, count in s["action_distribution"].items():
                agg_actions[label] = agg_actions.get(label, 0) + count

        total_actions = max(sum(agg_actions.values()), 1)
        action_fractions = {
            label: round(count / total_actions, 3)
            for label, count in agg_actions.items()
        }

        # Trend: compare last 3 sessions' skill gain to the overall average
        recent = sessions[-3:]
        recent_avg_gain = sum(s["skill_gain"] for s in recent) / len(recent)

        recommendation = self._build_recommendation(
            avg_skill_gain=avg_skill_gain,
            recent_avg_gain=recent_avg_gain,
            latest_skill=latest_skill,
            action_fractions=action_fractions,
            sessions_completed=sessions_completed,
        )

        return {
            "student_id":          student_id,
            "sessions_completed":  sessions_completed,
            "avg_skill_gain":      avg_skill_gain,
            "best_session_reward": best_session_reward,
            "recommendation":      recommendation,
            # Supporting detail — useful for plots and diagnostics
            "latest_skill":        latest_skill,
            "recent_avg_gain":     round(recent_avg_gain, 6),
            "action_fractions":    action_fractions,
            "reward_history":      total_rewards,
            "skill_gain_history":  skill_gains,
        }

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def all_student_ids(self) -> list[str]:
        """Return a list of every student_id that has at least one logged session."""
        return list(self._sessions.keys())

    def session_count(self, student_id: str) -> int:
        """Return how many sessions have been logged for student_id (0 if unknown)."""
        return len(self._sessions.get(student_id, []))

    def clear(self, student_id: str = None) -> None:
        """
        Delete stored sessions.

        Args:
            student_id: If provided, clear only that student's history.
                        If None, clear all students.
        """
        if student_id is None:
            self._sessions.clear()
        else:
            self._sessions.pop(student_id, None)

    # ------------------------------------------------------------------
    # Internal recommendation logic
    # ------------------------------------------------------------------

    def _build_recommendation(
        self,
        avg_skill_gain:    float,
        recent_avg_gain:   float,
        latest_skill:      float,
        action_fractions:  dict[str, float],
        sessions_completed: int,
    ) -> str:
        """
        Produce a plain-English recommendation based on aggregated metrics.

        The recommendation is built by checking a priority-ordered set of
        heuristic rules. The first rule that fires wins and returns early,
        so the most critical signal always surfaces first.

        Priority order:
          1. Not enough data → ask for more sessions.
          2. Skill is declining recently → agent is over-challenging the student.
          3. Skill not growing at all → agent may be under-challenging or stuck.
          4. Action distribution is skewed → agent overuses one difficulty level.
          5. Student is advanced → suggest expanding the topic set.
          6. Default: training is progressing well.

        Args:
            avg_skill_gain:     Mean skill delta per session (all history).
            recent_avg_gain:    Mean skill delta for the last three sessions.
            latest_skill:       Student's most recently recorded skill level.
            action_fractions:   Dict mapping action label → fraction of total actions.
            sessions_completed: Total sessions logged so far.

        Returns:
            A human-readable recommendation string.
        """
        # 1. Too few sessions to draw reliable conclusions
        if sessions_completed < 3:
            return (
                "Not enough sessions to make a reliable recommendation. "
                "Log at least 3 sessions for this student."
            )

        # 2. Recent skill is trending downward — the agent is likely presenting
        #    questions that are too hard, causing repeated failures
        if recent_avg_gain < -0.01:
            return (
                f"Student skill has declined over the last {min(sessions_completed, 3)} sessions "
                f"(recent gain: {recent_avg_gain:+.4f}). "
                "The agent is likely choosing questions above the Zone of Proximal Development. "
                "Consider reducing epsilon decay speed or lowering the hard-question reward."
            )

        # 3. No meaningful skill growth — agent may be stuck on easy questions
        if avg_skill_gain <= 0.005:
            easy_frac = action_fractions.get("easy", 0.0)
            if easy_frac > 0.5:
                return (
                    f"Average skill gain is very low ({avg_skill_gain:+.4f}) and the agent "
                    f"selects 'easy' questions {easy_frac:.0%} of the time. "
                    "The student is not being challenged enough. "
                    "Increase the ZPD bonus weight or raise the epsilon floor to encourage exploration."
                )
            return (
                f"Average skill gain is very low ({avg_skill_gain:+.4f}). "
                "The agent does not appear to be moving the student forward. "
                "Check reward shaping and ensure the ZPD bonus is being optimised."
            )

        # 4. Action distribution is heavily skewed toward one difficulty level
        for label in ("easy", "medium", "hard"):
            frac = action_fractions.get(label, 0.0)
            if frac > 0.70:
                return (
                    f"The agent selects '{label}' questions {frac:.0%} of the time. "
                    "A well-tuned agent should vary difficulty to match the student's "
                    "improving skill. Consider training for more episodes or reviewing "
                    "the ZPD reward signal."
                )

        # 5. Student is highly skilled — time to diversify or expand topics
        if latest_skill >= 0.80:
            return (
                f"Student has reached a high skill level ({latest_skill:.2f}). "
                "Consider adding more topics or increasing question difficulty range "
                "to keep the student in their Zone of Proximal Development."
            )

        # 6. Everything looks healthy
        return (
            f"Training is progressing well. "
            f"Average skill gain: {avg_skill_gain:+.4f} per session. "
            f"Latest skill: {latest_skill:.2f}. "
            "Continue training and monitor for plateau behaviour."
        )
