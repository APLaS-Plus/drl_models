import os
from pathlib import Path
import datetime

import torch
import torch.nn as nn
import torch.functional as f
from torch.utils.tensorboard import SummaryWriter
from torchrl.collectors import SyncDataCollector
from torchrl.data import LazyMemmapStorage, ReplayBuffer, TensorDictReplayBuffer
from torchrl.data.replay_buffers.storages import ListStorage
from torchrl.data.replay_buffers.samplers import RandomSampler
from tensordict import TensorDict
import tensorboard

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from rich.progress import track

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models import *

# config
torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)

# device = "cuda" if torch.cuda.is_available() else "cpu"
method = "double_dqn"  # "dqn" or "double_dqn"
gamma = 0.99
episodes = 1_000_000
save_model_freq = 10000
target_update_freq = 1000
lr = 5e-4
start_rb_len = 10_000
rb_size = start_rb_len * 10
bg_eps = 1.0
ed_eps = 0.01
random_episodes = episodes // 3
batch_size = 64
eval_freq = 10000
rms_update_freq = 10000
rms_update_batch_size = 5000


ROOT_PATH = Path(__file__).parent.resolve()
runs_base_path = ROOT_PATH / "runs"
os.makedirs(str(runs_base_path), exist_ok=True)

# Find next available run number
run_num = 1
while (runs_base_path / f"run{run_num}").exists():
    run_num += 1

model_save_path = runs_base_path / f"run{run_num}"
tensorboard_path = runs_base_path / "tensorboard" / f"run{run_num}"
os.makedirs(str(model_save_path), exist_ok=True)
os.makedirs(str(tensorboard_path), exist_ok=True)


def linear_decrease(bg, ed, len, i):
    return ed + max(len - i, 0) / len * bg


def select_action(agent, action_dim, obs, eps):
    if np.random.random() < eps:
        return np.random.randint(0, action_dim)
    else:
        with torch.no_grad():
            q = agent(torch.Tensor(obs).to(device).to(torch.float32).unsqueeze(0))
            return torch.argmax(q).item()


# make env and test
print("build env")
env = gym.make(
    "LunarLander-v3",
    continuous=False,
    gravity=-10.0,
    enable_wind=True,
    wind_power=15.0,
    turbulence_power=1.5,
    render_mode="rgb_array",
)
test_env = gym.make(
    "LunarLander-v3",
    continuous=False,
    gravity=-10.0,
    enable_wind=True,
    wind_power=15.0,
    turbulence_power=1.5,
    render_mode="rgb_array",
)
observation, info = env.reset()

action_sample = env.action_space.sample()
action_dim = env.action_space.n
print(f"action sample {action_sample}")
print(f"action dim {action_dim}")

observation, reward, terminated, truncated, _ = env.step(action_sample)
print(f"observation {observation}")
print(f"observation dim {len(observation)}")
print(f"reward {reward}")
print(f"terminated {terminated}")
print(f"truncated {truncated}")

# model
agent = DQNAgent(len(observation), action_dim)
print(agent)
target_agent = DQNAgent(len(observation), action_dim)
target_agent.eval()
target_agent.load_state_dict(agent.state_dict())

rms = RuningMeanStd(len(observation))

agent.to(device)
target_agent.to(device)
rms.to(device)
torch.compile(agent)
torch.compile(target_agent)
torch.compile(rms)

opti = torch.optim.Adam(agent.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.LinearLR(opti, 1, 0.05, episodes)
loss_fn = nn.MSELoss()

# log
writer = SummaryWriter(log_dir=str(tensorboard_path))

# rb
rb = TensorDictReplayBuffer(
    storage=ListStorage(max_size=rb_size),
    sampler=RandomSampler(),
    batch_size=batch_size,
    # device=device,
)

# train
obs, _ = env.reset()
best_reward = float("-inf")
for i in track(range(episodes + start_rb_len), description="Train"):
    # print(i)
    eps = bg_eps
    if i < start_rb_len:
        action = np.random.randint(0, action_dim)
    else:
        eps = linear_decrease(bg_eps, ed_eps, random_episodes, i - start_rb_len)
        norm_obs = rms(obs)
        action = select_action(agent, action_dim, norm_obs, eps)

    data = {
        "obs": torch.tensor(obs, dtype=torch.float32),
        "action": torch.tensor([action], dtype=torch.long),
    }

    obs, rw, terminated, truncated, _ = env.step(action)

    data[("next", "obs")] = torch.tensor(obs, dtype=torch.float32)
    data[("next", "rw")] = torch.tensor([rw], dtype=torch.float32)
    data[("next", "done")] = torch.tensor([terminated or truncated], dtype=torch.bool)
    # print(data)
    data = TensorDict(data, batch_size=[])
    rb.add(data.to(device))

    if terminated or truncated:
        obs, _ = env.reset()

    if i >= start_rb_len:
        if i % rms_update_freq == 0:
            obs_batch = (
                rb.sample(batch_size=rms_update_batch_size).to(device).get("obs")
            )
            rms(obs, True)
        simple = rb.sample().to(device)
        obs_batch = simple.get("obs")
        action_batch = simple.get("action")
        next_obs_batch = simple.get(("next", "obs"))
        reward_batch = simple.get(("next", "rw"))
        done_batch = simple.get(("next", "done"))

        obs_batch = rms(obs_batch)
        next_obs_batch = rms(next_obs_batch)
        # print(obs_batch.size())
        # print(action_batch.size())
        # print(reward_batch.size())
        # print(done_batch.size())

        with torch.no_grad():
            if method == "double_dqn":
                next_q_curr = agent(next_obs_batch)
                best_actions = next_q_curr.argmax(dim=1, keepdim=True)
                next_q_target = target_agent(next_obs_batch)
                max_next_q = next_q_target.gather(dim=1, index=best_actions)
            elif method == "dqn":  # dqn
                next_q_target = target_agent(next_obs_batch)
                max_next_q = next_q_target.max(dim=1, keepdim=True)[0]
            target_q = reward_batch + (gamma * max_next_q * (~done_batch).float())

        all_curr_q = agent(obs_batch)
        curr_q = all_curr_q.gather(dim=1, index=action_batch)
        loss = loss_fn(curr_q, target_q)

        opti.zero_grad()
        loss.backward()
        opti.step()
        scheduler.step()

        writer.add_scalar("train/loss", loss, i)
        writer.add_scalar("train/eps", eps, i)
        writer.add_scalar("train/lr", opti.param_groups[0]["lr"], i)

        if i % target_update_freq == 0:
            target_agent.load_state_dict(agent.state_dict())

        if i % eval_freq == 0:
            test_rewards = []
            test_episode_counts = []
            for _ in range(10):
                test_obs, _ = test_env.reset()
                test_done = False
                test_sum_reward = 0.0
                test_episode_count = 0
                while not test_done:
                    test_episode_count += 1
                    test_obs = rms(test_obs)
                    test_action = agent.get_action(test_obs)
                    test_obs, test_rw, test_terminated, test_truncated, _ = (
                        test_env.step(test_action)
                    )
                    test_sum_reward += test_rw
                    test_done = test_terminated or test_truncated

                test_episode_counts.append(test_episode_count)
                test_rewards.append(test_sum_reward)

            if np.mean(test_rewards) > best_reward:
                agent.save_state_dict(model_save_path / "best.pth")
                rms.save_state_dict(model_save_path / "best_rms.pth")

            writer.add_scalar("eval/reward", np.mean(test_rewards), i // eval_freq)
            writer.add_scalar("eval/len", np.mean(test_episode_counts), i // eval_freq)
            print(
                f"[info] test {i//eval_freq} use {np.mean(test_episode_counts).item()} steps and get {np.mean(test_rewards).item()} score"
            )
            # print(f"[info] rewards: {test_rewards}, steps counts: {test_episode_counts}")

        if i % save_model_freq == 0:
            agent.save_state_dict(model_save_path / "model" / f"dqn_{i}.pth")
            rms.save_state_dict(model_save_path / "model" / f"dqn_rms_{i}.pth")

agent.save_state_dict(model_save_path / "final.pth")
rms.save_state_dict(model_save_path / "final_rms.pth")
writer.flush()
writer.close()
