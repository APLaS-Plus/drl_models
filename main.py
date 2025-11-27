import gymnasium as gym
from ppo import PPO
import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# make env and test
print("build env")
env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0,  enable_wind=False, wind_power=15.0, turbulence_power=1.5, render_mode="rgb_array")
observation, info = env.reset()

action_sample = env.action_space.sample()
print(f"action sample {action_sample}")

observation, reward, terminated, truncated, _ = env.step(action_sample)
print(f"observation {observation}")
print(f"reward {reward}")
print(f"terminated {terminated}")
print(f"truncated {truncated}")

# config
torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)

# 创建保存模型的目录
model_save_dir = "saved_models"
os.makedirs(model_save_dir, exist_ok=True)

episodes = 10000
save_interval = 100  # 每100个episode保存一次模型
# 修改后的训练配置
train_config = {
    "gamma": 0.99,
    "lambda": 0.95,
    "update_epochs": 4,
    "ppo_epsilon": 0.2,
    "entropy_weight": 0.03,
    "critic_weight": 0.5,
    "actor_lr": 0.0004,
    "critic_lr": 0.001,
}

# define model
agent = PPO(observation_dim=len(observation),action_dim=4, train_config=train_config)
episodes_rewards = []
best_reward = float('-inf')  # 记录最佳奖励
for i in range(episodes):
    observation, _ = env.reset()
    episodes_reward = 0
    episode_rewords = []
    
    # 收集一个完整episode的数据
    for j in range(100000):
        action = agent.select_action(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        agent.memory["rewards"].append(reward)
        agent.memory["is_terminals"].append(terminated or truncated)
        episodes_reward = episodes_reward + reward
        episode_rewords.append(reward)
        if terminated or truncated:
            break
    
    # 在episode结束后进行一次更新（如果有数据的话）
    if len(agent.memory["observations"]) > 0:
        agent.update()
    
    print(f"Episode {i} reward: {episodes_reward:.2f} use {j+1} steps, max reward {max(episode_rewords):.3f} min reward {min(episode_rewords):.3f}")
    episodes_rewards.append(episodes_reward)
    
    # 保存最佳模型
    if episodes_reward > best_reward:
        best_reward = episodes_reward
        best_model_path = os.path.join(model_save_dir, "best_model.pth")
        torch.save({
            'policy_state_dict': agent.policy.state_dict(),
            'optimizer1_state_dict': agent.optimizer1.state_dict(),
            'optimizer2_state_dict': agent.optimizer2.state_dict(),
            'episode': i,
            'reward': episodes_reward,
            'train_config': train_config
        }, best_model_path)
        print(f"New best model saved! Reward: {best_reward:.2f}")
    
    # 定期保存模型
    if (i + 1) % save_interval == 0:
        checkpoint_path = os.path.join(model_save_dir, f"checkpoint_episode_{i+1}.pth")
        torch.save({
            'policy_state_dict': agent.policy.state_dict(),
            'optimizer1_state_dict': agent.optimizer1.state_dict(),
            'optimizer2_state_dict': agent.optimizer2.state_dict(),
            'episode': i,
            'reward': episodes_reward,
            'train_config': train_config,
            'episodes_rewards': episodes_rewards
        }, checkpoint_path)
        print(f"Checkpoint saved at episode {i+1}")

# 保存最终模型
final_model_path = os.path.join(model_save_dir, "final_model.pth")
torch.save({
    'policy_state_dict': agent.policy.state_dict(),
    'optimizer1_state_dict': agent.optimizer1.state_dict(),
    'optimizer2_state_dict': agent.optimizer2.state_dict(),
    'episodes': episodes,
    'train_config': train_config,
    'episodes_rewards': episodes_rewards,
    'best_reward': best_reward
}, final_model_path)
print(f"Final model saved! Best reward achieved: {best_reward:.2f}")

# draw train results
plt.figure()
plt.plot(range(1, len(episodes_rewards) + 1), episodes_rewards, label='Episode Rewards')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Training Rewards Over Episodes')

plt.savefig("train_reward.png")