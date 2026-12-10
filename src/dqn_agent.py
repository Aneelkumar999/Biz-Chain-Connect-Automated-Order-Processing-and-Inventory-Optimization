import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQN(nn.Module):
    """Deep Q-Network multi-layer perceptron architecture.
    
    Compatible with both standard DQN and Double DQN (DDQN) formulations.
    """
    def __init__(self, state_dim: int = 4, action_dim: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Architectural alias for Double DQN
DoubleDQN = DQN


class DQNAgent:
    """Reinforcement learning agent supporting both Double DQN (default) and standard DQN.
    
    Double DQN (van Hasselt et al., 2015) decouples greedy action selection
    from target evaluation to eliminate positive overestimation bias in Q-learning:
        a* = argmax_a Q(s', a; theta)
        target = r + gamma * Q(s', a*; theta^-)
    """

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 6,
        double_dqn: bool = True,
        lr: float = 0.0005,
        gamma: float = 0.95,
        batch_size: int = 64,
        min_replay_size: int = 200,
        tau: float = 0.005,
        memory_maxlen: int = 20000,
    ):
        self.device = torch.device("cpu")
        self.action_dim = action_dim
        self.double_dqn = double_dqn
        self.gamma = gamma
        self.batch_size = batch_size
        self.min_replay_size = min_replay_size
        self.tau = tau

        # Online network (for action selection & gradient updates)
        self.model = DQN(state_dim, action_dim).to(self.device)
        # Target network (for stable bootstrap evaluation)
        self.target_model = DQN(state_dim, action_dim).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        # Smooth L1 (Huber) loss is significantly more stable against extreme penalty cliffs
        self.loss_fn = nn.SmoothL1Loss()

        self.memory = deque(maxlen=memory_maxlen)

        # Exploration parameters
        self.epsilon = 1.0
        self.epsilon_decay = 0.985
        self.epsilon_min = 0.05

    def act(self, state, greedy: bool = False) -> int:
        """Select action via epsilon-greedy strategy, or pure greedy if greedy=True."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vals = self.model(state_t)
        return int(torch.argmax(q_vals).item())

    def remember(self, s, a, r, ns, done):
        """Append transition tuple to the experience replay buffer."""
        self.memory.append((s, a, r, ns, done))

    def replay(self):
        """Perform one step of experience replay training using Double DQN or DQN."""
        if len(self.memory) < self.min_replay_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.FloatTensor(np.array(states, dtype=np.float32)).to(self.device)
        actions_t = torch.LongTensor(np.array(actions, dtype=np.int64)).unsqueeze(1).to(self.device)
        rewards_t = torch.FloatTensor(np.array(rewards, dtype=np.float32)).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states, dtype=np.float32)).to(self.device)
        dones_t = torch.FloatTensor(np.array(dones, dtype=np.float32)).to(self.device)

        # Current Q estimates for chosen actions
        q_vals = self.model(states_t).gather(1, actions_t).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: action selection via online model, evaluation via target model
                next_actions = self.model(next_states_t).argmax(dim=1, keepdim=True)
                next_q_vals = self.target_model(next_states_t).gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN: max action evaluated by target model
                next_q_vals = self.target_model(next_states_t).max(1)[0]

            targets = rewards_t + (1.0 - dones_t) * self.gamma * next_q_vals

        loss = self.loss_fn(q_vals, targets)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients from steep reward spikes
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Polyak soft target update
        if self.tau is not None and self.tau > 0:
            for tp, p in zip(self.target_model.parameters(), self.model.parameters()):
                tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

        return float(loss.item())

    def update_target(self):
        """Hard update target model parameters from online model."""
        self.target_model.load_state_dict(self.model.state_dict())


# Expressive class alias
DoubleDQNAgent = DQNAgent


def load_ddqn_checkpoint(
    checkpoint_path,
    state_dim: int = 4,
    action_dim: int = 6,
    device: str = "cpu",
) -> DoubleDQN:
    """Strictly load a Double DQN checkpoint into the canonical 4D MLP architecture.

    Raises FileNotFoundError if missing, or RuntimeError with a descriptive
    message if the checkpoint keys or tensor shapes do not match ``strict=True``.
    """
    from pathlib import Path

    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"DDQN checkpoint not found: {path}")

    state_dict = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Invalid DDQN checkpoint format in {path}: expected state_dict dict")

    model = DoubleDQN(state_dim=state_dim, action_dim=action_dim).to(device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Incompatible DDQN checkpoint '{path.name}' for canonical "
            f"DoubleDQN(state_dim={state_dim}, action_dim={action_dim}): {exc}"
        ) from exc

    model.eval()
    return model
