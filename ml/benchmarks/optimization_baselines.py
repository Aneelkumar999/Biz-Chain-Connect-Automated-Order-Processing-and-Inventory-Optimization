import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import logging

logger = logging.getLogger(__name__)

class StandardDQNAgent:
    """Standard Deep Q-Network Agent without target network action separation."""
    def __init__(self, state_dim, action_dim, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, action_dim)
        ).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.memory = deque(maxlen=10000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.action_dim = action_dim

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.policy_net(state_t).argmax().item()

    def update(self, batch_size=64):
        if len(self.memory) < batch_size:
            return
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Standard DQN Loss
        max_next_q = self.policy_net(next_states).max(1)[0]
        target_q = rewards + self.gamma * max_next_q * (1 - dones)
        current_q = self.policy_net(states).gather(1, actions).squeeze()
        
        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class ClassicalsSPolicy:
    """Classical (s, S) Inventory Control Policy."""
    def __init__(self, reorder_point_s=20, target_stock_S=100):
        self.s = reorder_point_s
        self.S = target_stock_S

    def get_order_quantity(self, current_inventory):
        if current_inventory <= self.s:
            deficit = self.S - current_inventory
            # map to closest action in action space [0, 10, 20, 50, 100]
            action_space = [0, 10, 20, 50, 100]
            action_idx = min(range(len(action_space)), key=lambda i: abs(action_space[i] - deficit))
            return action_idx
        return 0 # Action index 0 -> 0 units


class ClassicalEOQPolicy:
    """Economic Order Quantity (EOQ) Policy with Safety Stock."""
    def __init__(self, holding_cost=0.1, ordering_cost=5.0, mean_demand=25.0):
        # EOQ = sqrt((2 * Demand * OrderingCost) / HoldingCost)
        self.eoq = np.sqrt((2 * mean_demand * ordering_cost) / holding_cost)
        self.safety_stock = mean_demand * 0.5

    def get_order_quantity(self, current_inventory):
        if current_inventory <= self.safety_stock:
            action_space = [0, 10, 20, 50, 100]
            action_idx = min(range(len(action_space)), key=lambda i: abs(action_space[i] - self.eoq))
            return action_idx
        return 0
