"""
Proximal Policy Optimisation (PPO) agent for the Dewey adaptive tutoring system.

PPO is a policy-gradient algorithm: instead of learning Q-values and deriving
a policy from them (like DQN), it directly parameterises and optimises π(a|s) —
the probability distribution over actions given a state.

Key ideas implemented here:
  - ActorCritic network  : shared feature layers feed both the policy (actor)
                           and the value function (critic).
  - GAE                  : Generalised Advantage Estimation reduces variance in
                           policy-gradient updates without introducing much bias.
  - Clipped surrogate    : PPO's core trick — limits how far the policy can move
                           in one update, preventing destructive large steps.
  - Multiple epochs      : re-uses each collected rollout for several gradient
                           steps, making PPO more sample-efficient than vanilla PG.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import Tuple


# ---------------------------------------------------------------------------
# Shared ActorCritic network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """
    Neural network with a shared trunk and two heads.

    ACTOR HEAD  — outputs a probability distribution over actions (softmax).
                  The agent samples from this distribution to choose actions.
    CRITIC HEAD — outputs a single scalar V(s), the expected total future
                  reward from state s. Used to estimate advantages.

    Shared trunk (Tanh activations):
      Tanh is preferred over ReLU in policy-gradient methods because it keeps
      activations bounded in (−1, 1), which produces smoother, more stable
      gradients when the policy is close to saturation.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        """
        Build the shared trunk and both output heads.

        Args:
            state_dim:  Number of features in the state vector.
            action_dim: Number of discrete actions.
            hidden_dim: Width of each shared hidden layer (default 64).
        """
        super().__init__()

        # Shared feature extractor — both heads read from this representation
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor head: projects shared features → unnormalised logits → softmax
        # Softmax ensures the outputs sum to 1 and can be treated as probabilities
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )

        # Critic head: projects shared features → single scalar value estimate
        # No activation — V(s) can be any real number
        self.critic_head = nn.Linear(hidden_dim, 1)

        # Initialise weights with small values for stable early training
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply orthogonal initialisation — standard practice for PPO networks."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass returning both action probs and state value.

        Args:
            x: State tensor of shape (batch_size, state_dim).

        Returns:
            action_probs: Tensor (batch_size, action_dim) — probability of each action.
            value:        Tensor (batch_size, 1)          — estimated V(s).
        """
        features = self.shared(x)
        return self.actor_head(features), self.critic_head(features)

    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return only action probabilities (used during rollout collection)."""
        return self.actor_head(self.shared(x))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Return only the value estimate (used during GAE bootstrap)."""
        return self.critic_head(self.shared(x))


# ---------------------------------------------------------------------------
# Rollout buffer — stores one batch of on-policy experience
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """
    Temporary store for one rollout of on-policy transitions.

    PPO is an on-policy algorithm: it collects a batch of experience under the
    current policy, updates the policy, then discards that experience and
    starts fresh. This differs from DQN's off-policy replay buffer where old
    transitions can be reused across many updates.
    """

    def __init__(self) -> None:
        self.states:    list[np.ndarray] = []
        self.actions:   list[int]        = []
        self.log_probs: list[float]      = []  # log π(a|s) at collection time
        self.rewards:   list[float]      = []
        self.values:    list[float]      = []  # V(s) estimates at each step
        self.dones:     list[bool]       = []

    def store(
        self,
        state:    np.ndarray,
        action:   int,
        log_prob: float,
        reward:   float,
        value:    float,
        done:     bool,
    ) -> None:
        """Append one transition to the buffer."""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self) -> None:
        """Discard all stored transitions after a policy update."""
        self.__init__()

    def __len__(self) -> int:
        return len(self.rewards)


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------

class PPOAgent:
    """
    Proximal Policy Optimisation agent that learns an adaptive tutoring policy.

    HOW PPO WORKS (big picture):
      1. Rollout phase: run the current policy in the environment for N steps,
         recording (s, a, log π(a|s), r, V(s), done) at each step.
      2. Advantage phase: use GAE to estimate how much better each action was
         compared to the baseline V(s).
      3. Update phase: loop over the rollout data for K epochs, computing
         the clipped surrogate loss and updating network weights.
         The clip prevents any single update from changing the policy too much.
      4. Discard the rollout and repeat.

    This on-policy loop guarantees that the old log-probabilities stored in the
    buffer are still close to the current policy's probabilities — the
    key assumption that makes the clipped objective valid.
    """

    def __init__(
        self,
        state_dim:        int,
        action_dim:       int,
        hidden_dim:       int   = 64,
        lr:               float = 3e-4,
        gamma:            float = 0.99,
        gae_lambda:       float = 0.95,
        clip_eps:         float = 0.2,
        value_loss_coef:  float = 0.5,
        entropy_coef:     float = 0.01,
        update_epochs:    int   = 3,
        device:           str   = "cpu",
    ):
        """
        Initialise the PPO agent.

        Args:
            state_dim:       Dimension of the observation vector.
            action_dim:      Number of discrete actions.
            hidden_dim:      Hidden layer width in the ActorCritic network.
            lr:              Adam learning rate.
            gamma:           Discount factor γ — how much future rewards matter.
            gae_lambda:      GAE λ trade-off between bias (λ=0) and variance (λ=1).
                             λ=0.95 is the standard PPO default.
            clip_eps:        PPO clipping range ε — keeps the policy update inside
                             [1−ε, 1+ε] of the old policy. ε=0.2 is the default.
            value_loss_coef: Weight of the critic loss in the combined objective.
            entropy_coef:    Weight of the entropy bonus — encourages exploration
                             by penalising overly confident distributions.
            update_epochs:   Number of passes over the rollout data per update.
            device:          Torch device ("cpu" or "cuda").
        """
        self.gamma           = gamma
        self.gae_lambda      = gae_lambda
        self.clip_eps        = clip_eps
        self.value_loss_coef = value_loss_coef
        self.entropy_coef    = entropy_coef
        self.update_epochs   = update_epochs
        self.device          = torch.device(device)

        self.actor_critic = ActorCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer    = optim.Adam(self.actor_critic.parameters(), lr=lr)
        self.buffer       = RolloutBuffer()

    # ------------------------------------------------------------------
    # Action selection (rollout phase)
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """
        Sample an action from the current policy π(·|s).

        We use torch.distributions.Categorical to handle the discrete action
        distribution cleanly — it also computes log-probabilities and entropy
        without numerical issues (e.g. log(0)).

        Args:
            state: Current observation, shape (state_dim,).

        Returns:
            action:   Sampled integer action.
            log_prob: log π(action|state) — stored for the PPO ratio later.
            value:    V(state) from the critic — stored for GAE computation.
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action_probs, value = self.actor_critic(state_tensor)

        dist     = Categorical(action_probs)
        action   = dist.sample()
        log_prob = dist.log_prob(action)

        return int(action.item()), float(log_prob.item()), float(value.item())

    # ------------------------------------------------------------------
    # Storing experience
    # ------------------------------------------------------------------

    def store_transition(
        self,
        state:    np.ndarray,
        action:   int,
        log_prob: float,
        reward:   float,
        value:    float,
        done:     bool,
    ) -> None:
        """
        Save one transition to the rollout buffer.

        Args:
            state:    Observation at this step.
            action:   Action taken.
            log_prob: Log-probability of the action under the policy that collected it.
            reward:   Scalar reward from the environment.
            value:    Critic's V(state) estimate at this step.
            done:     Whether the episode ended after this step.
        """
        self.buffer.store(state, action, log_prob, reward, value, done)

    # ------------------------------------------------------------------
    # Generalised Advantage Estimation
    # ------------------------------------------------------------------

    def _compute_gae(
        self, last_value: float, last_done: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute GAE advantages and discounted returns for the stored rollout.

        WHAT IS AN ADVANTAGE?
          A(s, a) = Q(s, a) − V(s)
          It measures how much better action a was compared to the average
          action from state s. Positive advantage → action was better than
          average; negative → it was worse.

        WHY GAE INSTEAD OF PLAIN TD ERROR?
          A simple 1-step advantage: A_t = r_t + γ V(s_{t+1}) − V(s_t)
          is low-variance but high-bias (it depends on how accurate V is).
          A Monte-Carlo advantage: A_t = Σ γ^k r_{t+k} − V(s_t)
          is unbiased but high-variance (long sums amplify noise).

          GAE interpolates with λ ∈ [0, 1]:
            δ_t   = r_t + γ V(s_{t+1})(1−done) − V(s_t)   ← TD error
            A_t   = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + …

          λ=0 collapses to 1-step TD; λ=1 collapses to Monte-Carlo.
          λ=0.95 is the empirically well-tuned PPO default.

        We compute backwards through time, which is O(T) and avoids storing
        the full sum explicitly.

        Args:
            last_value: V(s_T) for bootstrapping the final TD error.
                        If the episode ended, this should be 0.
            last_done:  Whether the last collected step was terminal.

        Returns:
            advantages: Normalised advantage tensor of shape (T,).
            returns:    Discounted return targets for the critic, shape (T,).
        """
        rewards   = self.buffer.rewards
        values    = self.buffer.values
        dones     = self.buffer.dones
        T         = len(rewards)

        advantages = np.zeros(T, dtype=np.float32)
        gae        = 0.0

        # Sweep backwards: each step's advantage builds on the next step's
        for t in reversed(range(T)):
            # Bootstrap next-step value; zero out at episode boundaries
            if t == T - 1:
                next_value = last_value * (1.0 - float(last_done))
            else:
                next_value = values[t + 1] * (1.0 - float(dones[t + 1]))

            # TD error: how much better was the actual outcome vs. our estimate?
            delta = rewards[t] + self.gamma * next_value - values[t]

            # GAE: accumulate discounted TD errors; zero gae at episode end
            gae = delta + self.gamma * self.gae_lambda * (1.0 - float(dones[t])) * gae
            advantages[t] = gae

        # Critic targets = advantages + value baselines (Q = A + V)
        returns = advantages + np.array(values, dtype=np.float32)

        # Normalise advantages to zero mean / unit std — reduces gradient variance
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return (
            torch.FloatTensor(advantages).to(self.device),
            torch.FloatTensor(returns).to(self.device),
        )

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def learn(self, last_value: float = 0.0, last_done: bool = False) -> dict:
        """
        Run PPO update epochs on the current rollout buffer, then clear it.

        THE PPO CLIPPED SURROGATE OBJECTIVE:

          Vanilla policy gradient maximises:   E[ log π(a|s) · A ]
          Problem: a large gradient step can push the policy to a very different
          region where the advantage estimates are stale and unreliable.
          Once you step off a cliff there is no coming back in the same update.

          PPO's fix — the probability ratio:
            ratio_t = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)

          ratio = 1.0  → policy unchanged at this (s,a) pair.
          ratio > 1.0  → new policy assigns higher probability than old.
          ratio < 1.0  → new policy assigns lower probability than old.

          Unclipped objective:   ratio · A   (same as vanilla PG up to a constant)
          Clipped objective:     clip(ratio, 1−ε, 1+ε) · A

          The final loss is:
            L_clip = E[ min(ratio · A,  clip(ratio, 1−ε, 1+ε) · A) ]

          WHY THE MIN?
            When A > 0 (good action):
              - We want ratio > 1 (do it more), but clip stops us at 1+ε.
              - If ratio exceeds 1+ε the min picks the clipped (smaller) value,
                removing the gradient — no incentive to push further.
            When A < 0 (bad action):
              - We want ratio < 1 (do it less), but clip floors us at 1−ε.
              - If ratio drops below 1−ε the min again picks the clipped term,
                removing the gradient — no incentive to suppress further.

          The clip therefore acts as a hard trust region: it lets the policy
          improve in the right direction but stops it from over-updating.

        Combined loss (maximise → negate for gradient descent):
          L = −L_clip  +  value_coef · MSE(V(s), returns)
                       −  entropy_coef · H[π(·|s)]

        Args:
            last_value: V(s_T) — critic estimate for the state after the rollout.
                        Pass 0.0 if the last step was a terminal state.
            last_done:  Whether the rollout ended at a terminal state.

        Returns:
            Dict with mean losses: policy_loss, value_loss, entropy, total_loss.
        """
        advantages, returns = self._compute_gae(last_value, last_done)

        # Convert stored rollout data to tensors
        states_t    = torch.FloatTensor(np.array(self.buffer.states)).to(self.device)
        actions_t   = torch.LongTensor(self.buffer.actions).to(self.device)
        old_log_probs_t = torch.FloatTensor(self.buffer.log_probs).to(self.device)

        # Accumulators for logging
        total_policy_loss  = 0.0
        total_value_loss   = 0.0
        total_entropy      = 0.0

        # --- K epochs: reuse the same rollout data multiple times ---
        # Each epoch sees the full rollout; the clipping keeps updates safe
        # even as the current policy drifts away from the collection policy.
        for _ in range(self.update_epochs):

            # Forward pass: get current policy probs and value estimates
            action_probs, values = self.actor_critic(states_t)
            dist                 = Categorical(action_probs)

            # Current log-probabilities for the actions that were actually taken
            curr_log_probs = dist.log_prob(actions_t)

            # Entropy: H[π] = −E[log π(a|s)]
            # Higher entropy = more spread-out distribution = more exploration
            entropy = dist.entropy().mean()

            # --- PPO probability ratio ---
            # Working in log-space first (log ratio = log π_new − log π_old)
            # then exponentiating is numerically more stable than dividing probs
            log_ratio = curr_log_probs - old_log_probs_t
            ratio     = torch.exp(log_ratio)          # π_θ / π_θ_old

            # --- Clipped surrogate loss ---
            unclipped = ratio * advantages
            clipped   = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages

            # min() makes the objective pessimistic: take whichever is worse
            # for the agent, preventing exploitation of the surrogate
            policy_loss = -torch.min(unclipped, clipped).mean()

            # --- Critic (value) loss ---
            # MSE between the network's V(s) and the GAE-computed returns
            value_loss = nn.functional.mse_loss(values.squeeze(-1), returns)

            # --- Combined loss ---
            # Subtract entropy to encourage the policy to stay exploratory
            loss = (
                policy_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef    * entropy
            )

            self.optimizer.zero_grad()
            loss.backward()
            # Clip gradients — PPO is sensitive to large gradient steps
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), max_norm=0.5)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss  += value_loss.item()
            total_entropy     += entropy.item()

        # Discard rollout — PPO only reuses data for update_epochs, then starts fresh
        self.buffer.clear()

        n = self.update_epochs
        return {
            "policy_loss": total_policy_loss / n,
            "value_loss":  total_value_loss  / n,
            "entropy":     total_entropy     / n,
            "total_loss":  (total_policy_loss + total_value_loss - total_entropy) / n,
        }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Save network weights and optimiser state to disk.

        Args:
            path: Destination file path (e.g. "checkpoints/ppo.pt").
        """
        torch.save(
            {
                "actor_critic": self.actor_critic.state_dict(),
                "optimizer":    self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        """
        Restore weights and optimiser state from a checkpoint.

        Args:
            path: Path to a file previously saved with save().
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint["actor_critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
