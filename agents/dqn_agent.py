"""
Deep Q-Network (DQN) agent for the Dewey adaptive tutoring system.

DQN is a value-based RL algorithm: instead of learning a policy directly,
it learns a Q-function Q(s, a) that estimates the total future reward the
agent will collect if it takes action a in state s and then acts optimally.
The agent always picks the action with the highest Q-value.

Key ideas implemented here:
  - Experience replay   : break correlations between consecutive samples.
  - Target network      : stabilise learning by fixing the regression target.
  - Epsilon-greedy      : balance exploring new actions vs. exploiting known ones.
  - Bellman update      : the recursive equation that defines optimal Q-values.
"""

import random
import collections
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------------------------------------------------------
# Neural network that approximates Q(s, a) for all actions simultaneously
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """
    Feedforward neural network that maps a state vector to Q-values.

    One output neuron per action — the value at index i is the estimated
    total future reward for taking action i in the current state.

    Architecture: Linear → ReLU → Linear → ReLU → Linear
                  (input)          (hidden1)         (hidden2)   (output)
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        """
        Build the Q-network layers.

        Args:
            state_dim:  Number of features in the state vector (4 for StudentEnv).
            action_dim: Number of discrete actions (4 for StudentEnv).
            hidden_dim: Width of each hidden layer (default 128).
        """
        super().__init__()

        # Two hidden layers give the network enough capacity to learn
        # non-linear relationships between states and Q-values
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),                        # ReLU keeps gradients healthy and is fast
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # raw Q-values, no activation needed
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: state → Q-values for every action.

        Args:
            x: State tensor of shape (batch_size, state_dim).

        Returns:
            Q-value tensor of shape (batch_size, action_dim).
        """
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay buffer — stores past experiences for random mini-batch sampling
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """
    Fixed-size circular buffer that stores (s, a, r, s', done) transitions.

    WHY we need this:
      Neural networks assume training samples are independent and identically
      distributed (i.i.d.). But consecutive environment steps are highly
      correlated (s_t → s_{t+1} are neighbours in time). Training on raw
      sequential data causes the network to overfit to recent transitions
      and forget earlier ones (catastrophic forgetting).

      By storing transitions in a buffer and sampling random mini-batches
      we break the temporal correlation and stabilise training.
    """

    # Named tuple makes indexing readable: batch.state, batch.action, …
    Transition = collections.namedtuple(
        "Transition", ["state", "action", "reward", "next_state", "done"]
    )

    def __init__(self, capacity: int = 10_000):
        """
        Args:
            capacity: Maximum number of transitions to keep.
                      When full, the oldest entry is automatically discarded.
        """
        # deque with maxlen acts as a circular buffer with O(1) append/pop
        self.buffer: collections.deque = collections.deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Save one transition to the buffer.

        Args:
            state:      Observation before the action.
            action:     Integer action taken.
            reward:     Scalar reward received.
            next_state: Observation after the action.
            done:       True if the episode ended after this step.
        """
        self.buffer.append(self.Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> "ReplayBuffer.Transition":
        """
        Draw a random mini-batch of transitions.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            A Transition namedtuple where each field is a stacked np.ndarray
            of shape (batch_size, …), ready for conversion to tensors.
        """
        batch = random.sample(self.buffer, batch_size)

        # Unzip the list of Transitions into separate arrays for each field
        states      = np.array([t.state      for t in batch], dtype=np.float32)
        actions     = np.array([t.action     for t in batch], dtype=np.int64)
        rewards     = np.array([t.reward     for t in batch], dtype=np.float32)
        next_states = np.array([t.next_state for t in batch], dtype=np.float32)
        dones       = np.array([t.done       for t in batch], dtype=np.float32)

        return self.Transition(states, actions, rewards, next_states, dones)

    def __len__(self) -> int:
        return len(self.buffer)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Deep Q-Network agent that learns to select tutoring actions.

    HOW DQN WORKS (big picture):
      1. The agent observes state s from the environment.
      2. With probability ε it picks a random action (exploration);
         otherwise it picks argmax_a Q(s, a) (exploitation).
      3. The environment returns reward r and next state s'.
      4. The transition (s, a, r, s', done) is stored in the replay buffer.
      5. A random mini-batch is sampled and used to update the Q-network
         via the Bellman equation (see learn() below).
      6. Every N steps the target network weights are copied from the
         online network to keep the regression target stable.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        device: str = "cpu",
    ):
        """
        Initialise the DQN agent and all its components.

        Args:
            state_dim:          Dimension of the state observation vector.
            action_dim:         Number of discrete actions available.
            hidden_dim:         Width of each hidden layer in the Q-network.
            lr:                 Learning rate for the Adam optimiser.
            gamma:              Discount factor γ ∈ [0, 1].
                                γ close to 1 means the agent values future
                                rewards almost as much as immediate ones.
            epsilon_start:      Initial exploration rate (1.0 = fully random).
            epsilon_end:        Minimum exploration rate after decay.
            epsilon_decay:      Multiplicative decay applied each step.
                                ε ← max(ε × decay, ε_end).
            buffer_capacity:    Maximum transitions stored in the replay buffer.
            batch_size:         Mini-batch size for each learning update.
            target_update_freq: Copy online → target network every this many steps.
            device:             Torch device string ("cpu" or "cuda").
        """
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)

        # --- Epsilon-greedy exploration schedule ---
        # We start fully random (ε=1) so the agent gathers diverse experience,
        # then gradually shift toward greedy exploitation as it learns.
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # --- Online network: the one we train every step ---
        self.online_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)

        # --- Target network: a frozen copy used to compute stable TD targets ---
        # Without this, the target would shift every gradient step, causing
        # the network to chase a moving target and diverge.
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # target net is never trained directly

        # Adam handles adaptive learning rates per parameter — works well for DQN
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)

        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # Step counter used to trigger target-network updates
        self._total_steps: int = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray) -> int:
        """
        Choose an action using the epsilon-greedy policy.

        EPSILON-GREEDY:
          With probability ε  → pick a random action  (explore the environment)
          With probability 1-ε → pick argmax Q(s, a)  (exploit learned knowledge)

        Early in training ε≈1 so the agent explores broadly and fills the
        replay buffer with varied experiences. As training proceeds ε shrinks
        toward ε_end=0.05, so the agent mostly exploits its learned policy
        while still occasionally trying unexpected actions.

        Args:
            state: Current environment observation, shape (state_dim,).

        Returns:
            Integer action index in [0, action_dim).
        """
        if random.random() < self.epsilon:
            # Exploration: uniformly random action
            return random.randrange(self.action_dim)

        # Exploitation: pick the action with the highest predicted Q-value
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # (1, state_dim)
        with torch.no_grad():
            q_values = self.online_net(state_tensor)          # (1, action_dim)
        return int(q_values.argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Storing experience
    # ------------------------------------------------------------------

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Save one (s, a, r, s', done) transition to the replay buffer.

        Args:
            state:      Observation before taking the action.
            action:     Action that was taken.
            reward:     Reward received from the environment.
            next_state: Observation after the action.
            done:       Whether the episode ended.
        """
        self.replay_buffer.push(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Learning step
    # ------------------------------------------------------------------

    def learn(self) -> float | None:
        """
        Sample a mini-batch from the replay buffer and update the Q-network.

        THE BELLMAN EQUATION (the heart of Q-learning):

          Q*(s, a) = r + γ · max_{a'} Q*(s', a')

        In words: the optimal Q-value of taking action a in state s equals
        the immediate reward r plus the discounted value of the best action
        available in the next state s'.

        We can't solve this exactly, so we use it as a regression target:
          target  = r + γ · max_{a'} Q_target(s', a')    ← computed from frozen target net
          prediction = Q_online(s, a)                      ← our current estimate

        We minimise MSE(prediction, target) via gradient descent.

        Returns:
            The scalar loss for this update, or None if the buffer is too
            small to fill a mini-batch yet.
        """
        # Wait until the buffer has enough samples to form a full mini-batch
        if len(self.replay_buffer) < self.batch_size:
            return None

        self._total_steps += 1

        # --- Sample a random mini-batch ---
        batch = self.replay_buffer.sample(self.batch_size)

        states      = torch.FloatTensor(batch.state).to(self.device)       # (B, state_dim)
        actions     = torch.LongTensor(batch.action).unsqueeze(1).to(self.device)  # (B, 1)
        rewards     = torch.FloatTensor(batch.reward).unsqueeze(1).to(self.device) # (B, 1)
        next_states = torch.FloatTensor(batch.next_state).to(self.device)  # (B, state_dim)
        dones       = torch.FloatTensor(batch.done).unsqueeze(1).to(self.device)   # (B, 1)

        # --- Compute current Q-value predictions ---
        # online_net outputs Q(s, a) for every action; we select the column
        # matching the action that was actually taken using gather()
        q_predicted = self.online_net(states).gather(1, actions)  # (B, 1)

        # --- Compute Bellman targets using the frozen target network ---
        with torch.no_grad():
            # max over actions: best Q-value achievable from next state
            q_next_max = self.target_net(next_states).max(dim=1, keepdim=True).values  # (B, 1)

            # If the episode ended (done=1), there is no future reward
            # so we zero out the next-state value for terminal transitions
            q_target = rewards + self.gamma * q_next_max * (1.0 - dones)  # (B, 1)

        # --- MSE loss between prediction and Bellman target ---
        loss = nn.functional.mse_loss(q_predicted, q_target)

        # --- Gradient descent step ---
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients in early training
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # --- Decay epsilon after each learning step ---
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_end)

        # --- Periodically copy online weights → target network ---
        # Hard update every target_update_freq steps keeps targets stable
        # without the complexity of soft (Polyak) averaging
        if self._total_steps % self.target_update_freq == 0:
            self._sync_target_network()

        return float(loss.item())

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _sync_target_network(self) -> None:
        """
        Copy all weights from the online network into the target network.

        WHY a target network?
          If we used the same network for both prediction AND target, every
          gradient step would move both simultaneously — like trying to hit
          a moving bullseye. The target network is updated infrequently so
          the regression target stays fixed long enough for learning to converge.
        """
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path: str) -> None:
        """
        Persist the online network weights to disk.

        Args:
            path: File path ending in .pt or .pth (e.g. "checkpoints/dqn.pt").
        """
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer":  self.optimizer.state_dict(),
                "epsilon":    self.epsilon,
                "total_steps": self._total_steps,
            },
            path,
        )

    def load(self, path: str) -> None:
        """
        Restore network weights and training state from a checkpoint.

        Args:
            path: Path to a checkpoint saved by save().
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self._total_steps = checkpoint["total_steps"]
