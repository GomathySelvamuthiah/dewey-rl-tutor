# Dewey RL Tutor

An adaptive AI tutoring system built with reinforcement learning. The agent learns to select questions of appropriate difficulty for a simulated student, maximising learning by keeping the student in their **Zone of Proximal Development (ZPD)** — challenged but not overwhelmed.

## Demo Video

[Dewey RL Tutor](https://youtu.be/VcHORKFbVdY)

Two RL algorithms are trained in sequence via a coordinator:
- **DQN** (Deep Q-Network) warms up exploration during the first 500 environment steps
- **PPO** (Proximal Policy Optimisation) takes over for the remaining training, converging to a stable tutoring policy

---

## Project Overview

The system models a tutoring session as a Markov Decision Process:

| Component | Description |
|---|---|
| **State** | `[skill_level, recent_accuracy, attempts_normalised, topic_id_normalised]` |
| **Actions** | `0` easy · `1` medium · `2` hard · `3` switch topic |
| **Reward** | Correctness signal + Gaussian ZPD bonus that peaks when difficulty ≈ skill + 0.15 |
| **Episode** | 100 steps per episode; skill updates after every question |

After 500 training episodes the agent reaches an average reward of ~90, compared to ~54 at episode 50, demonstrating clear policy improvement.

---

## Installation

Python 3.10 or higher is required.

```bash
git clone https://github.com/GomathySelvamuthiah/dewey-rl-tutor.git
cd dewey-rl-tutor
pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`):
```
torch
numpy
matplotlib
pandas
gymnasium
```

---

## How to Run Training

```bash
python experiments/train.py
```

This runs 500 episodes using `DeweyOrchestrator`, prints progress every 50 episodes, and saves two plots to `visualizations/`:

```
Episode   50/500  |  agent=PPO  |  avg_reward (last 50 ep) = +54.399  |  total_steps =   5000
Episode  100/500  |  agent=PPO  |  avg_reward (last 50 ep) = +81.518  |  total_steps =  10000
...
Episode  500/500  |  agent=PPO  |  avg_reward (last 50 ep) = +92.706  |  total_steps =  50000
```

---

## How to Run Tests

```bash
pytest tests/
```

33 tests covering the student environment:

```
tests/test_env.py::TestReset         — observation shape, dtype, values in [0,1], seed reproducibility
tests/test_env.py::TestStep          — return types, info keys, truncation flag
tests/test_env.py::TestTermination   — terminates after exactly 100 steps
tests/test_env.py::TestActions       — all 4 actions accepted, difficulty values, topic cycling
```

Expected output:
```
33 passed in 4.22s
```

---

## How to Generate Plots

```bash
python visualizations/plot_results.py
```

Runs a fresh training pass and writes three publication-quality figures to `visualizations/`:

| File | Description |
|---|---|
| `learning_curve.png` | Raw rewards + 20-ep rolling average; DQN phase shaded blue, PPO shaded coral |
| `dqn_vs_ppo.png` | Smoothed DQN and PPO reward curves on shared axes |
| `skill_gain.png` | Avg student skill gain per 100-episode block |

---

## Folder Structure

```
dewey-rl-tutor/
│
├── environment/
│   └── student_env.py          # Gymnasium env: simulated student, ZPD reward, IRT correctness model
│
├── agents/
│   ├── dqn_agent.py            # QNetwork, ReplayBuffer, DQNAgent with epsilon-greedy + Bellman update
│   └── ppo_agent.py            # ActorCritic, RolloutBuffer, PPOAgent with GAE + clipped surrogate loss
│
├── orchestrator/
│   └── dewey_orchestrator.py   # Coordinates DQN → PPO handoff; run_episode(), episode logging
│
├── tools/
│   └── custom_metrics_tool.py  # LearningMetricsTool: log_session(), get_report(), recommendations
│
├── experiments/
│   └── train.py                # 500-episode training loop, progress printing, plot generation
│
├── tests/
│   └── test_env.py             # 33 pytest tests for StudentEnv
│
├── visualizations/
│   ├── plot_results.py         # Publication-quality plot generator (3 figures)
│   ├── learning_curve.png
│   ├── dqn_vs_ppo.png
│   ├── skill_gain.png
│   └── agent_comparison.png
│
├── CLAUDE.md                   # Project conventions for Claude Code
├── requirements.txt
└── README.md
```

---

## Key Design Decisions

**Why DQN then PPO?**
DQN is off-policy and reuses experience from a replay buffer, making it efficient for early broad exploration. PPO is on-policy and converges to smoother policies but needs a reasonable starting signal. Running DQN first for 500 steps gives PPO a warm start.

**Zone of Proximal Development reward**
The ZPD bonus is a Gaussian centred at `skill + 0.15`. This means the agent is rewarded most when it picks questions just above the student's current ability — the region where learning happens fastest.

**Item Response Theory correctness model**
`p(correct) = sigmoid(5 × (skill − difficulty))`. A student with `skill=0.5` has a 73 % chance on an easy question (difficulty 0.2) and a 27 % chance on a hard one (difficulty 0.8), mirroring real psychometric data.
