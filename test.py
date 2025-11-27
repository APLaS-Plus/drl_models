import os
from pathlib import Path

import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# DQN Model Definition
class dqn_model(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=(128, 256, 256)):
        super(dqn_model, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        layers = [nn.Linear(obs_dim, self.hidden_dim[0])]
        for i in range(len(self.hidden_dim) - 1):
            layers.append(nn.LayerNorm(self.hidden_dim[i]))
            layers.append(nn.Tanh())
            if i != len(self.hidden_dim):
                layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))
        layers.append(nn.Linear(hidden_dim[-1], action_dim))
        
        self.func = nn.Sequential(*layers)

    def forward(self, obs):
        assert obs.size(-1) == self.obs_dim
        return self.func(obs)

    def get_action(self, obs):
        with torch.no_grad():
            q = self.forward(torch.Tensor(obs).to(device).to(torch.float32).unsqueeze(0))
            return torch.argmax(q).item()

# Build environment
env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0, enable_wind=True, wind_power=15.0, turbulence_power=1.5, render_mode="human")
observation, info = env.reset()

action_sample = env.action_space.sample()
print(f"action sample {action_sample}")

observation, reward, terminated, truncated, _ = env.step(action_sample)
print(f"observation {observation}")
print(f"reward {reward}")
print(f"terminated {terminated}")
print(f"truncated {truncated}")

# Initialize DQN agent
agent = dqn_model(obs_dim=len(observation), action_dim=4)
agent.to(device)

# Load model
model_path = Path(__file__).parent / "runs" / "run2" / "best.pth"
agent.load_state_dict(torch.load(model_path, map_location=device))
print(f"Model loaded from {model_path}")

# Test the agent
rewards = []
for i in range(10):
    observation, info = env.reset()
    single_reward = 0
    while True:
        action = agent.get_action(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        single_reward += reward
        if terminated or truncated:
            break
    rewards.append(single_reward)

print(f"Average reward over 10 episodes: {np.mean(rewards)}")
print(f"Success rate: {np.mean(np.array(rewards) >= 200)}")
