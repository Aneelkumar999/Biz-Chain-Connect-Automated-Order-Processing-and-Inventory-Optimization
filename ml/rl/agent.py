import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import os

# Purpose: Implement Double Deep Q-Network for reorder optimization.
# Best Practice: Use Target Network to stabilize training and Experience Replay to break correlations.

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x): return self.net(x)

class DoubleDQNAgent:
    def __init__(self, state_dim, action_dim):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.memory = deque(maxlen=10000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.action_dim = action_dim

    def select_action(self, state):
        if random.random() < self.epsilon: return random.randint(0, self.action_dim-1)
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.policy_net(state).argmax().item()

    def update(self, batch_size=64):
        if len(self.memory) < batch_size: return
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Double DQN: Policy net selects action, Target net evaluates it.
        next_actions = self.policy_net(next_states).argmax(1).unsqueeze(1)
        next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze()
        target_q_values = rewards + self.gamma * next_q_values * (1 - dones)

        current_q_values = self.policy_net(states).gather(1, actions).squeeze()
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_target(self): self.target_net.load_state_dict(self.policy_net.state_dict())
    def save(self, path='rl_model.pth'): torch.save(self.policy_net.state_dict(), path)

def train_agent(env, agent, episodes=200):
    rewards_history = []
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.memory.append((state, action, reward, next_state, done))
            agent.update()
            state = next_state
            total_reward += reward
        if ep % 10 == 0: agent.update_target()
        rewards_history.append(total_reward)
    _plot_rewards(rewards_history)

def _plot_rewards(history):
    os.makedirs('plots', exist_ok=True)
    plt.plot(history)
    plt.title('Reward vs Episodes')
    plt.savefig('plots/rl_rewards.png')
    plt.close()
