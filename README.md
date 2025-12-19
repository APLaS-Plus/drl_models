# Deep Reinforcement Learning 学习仓库

这是一个用于学习深度强化学习 (DRL) 算法的代码仓库，包含多种经典算法的 PyTorch 实现。

## 📚 包含的算法

| 算法 | 动作空间 | 描述 |
|------|----------|------|
| **DQN** (Deep Q-Network) | 离散 | 经典 DQN 及 Double DQN 实现 |
| **DDPG** (Deep Deterministic Policy Gradient) | 连续 | Actor-Critic 结构的确定性策略梯度算法 |
| **TD3** (Twin Delayed DDPG) | 连续 | DDPG 的改进版本，使用双 Critic 和延迟更新 |
| **SAC** (Soft Actor-Critic) | 连续 | 基于最大熵框架的 Actor-Critic 算法 |

## 🏗️ 项目结构

```
drl_models/
├── algorithms/           # 算法实现
│   ├── dqn.py           # DQN / Double DQN
│   ├── ddpg.py          # DDPG
│   ├── td3.py           # TD3
│   └── sac.py           # SAC
├── models/              # 神经网络模型
│   └── networks.py      # Actor, Critic 等网络定义
├── requirements.txt     # 依赖包
└── README.md            # 本文件
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行算法

每个算法文件都是独立的训练脚本，超参数直接在代码中配置，修改后直接运行即可：

```bash
# 训练 DQN (离散动作空间)
python algorithms/dqn.py

# 训练 DDPG (连续动作空间)
python algorithms/ddpg.py

# 训练 TD3 (连续动作空间)
python algorithms/td3.py

# 训练 SAC (连续动作空间)
python algorithms/sac.py
```

## ⚙️ 超参数配置

所有算法的超参数都直接在代码文件顶部定义，方便学习和修改。

以 DQN 为例（`algorithms/dqn.py`）：

```python
# 训练配置
gamma = 0.99              # 折扣因子
episodes = 1_000_000      # 训练步数
lr = 5e-4                 # 学习率
batch_size = 64           # 批次大小
bg_eps = 1.0              # 初始探索率
ed_eps = 0.01             # 最终探索率
target_update_freq = 1000 # 目标网络更新频率
```

## 🧠 神经网络模型

`models/networks.py` 中定义了所有共享的网络结构：

- **`DQNAgent`**: DQN 的 Q 网络
- **`SimpleActor`**: 确定性策略网络 (用于 DDPG, TD3)
- **`StochasticActor`**: 随机策略网络 (用于 SAC)
- **`Critic`**: Q 值评估网络
- **`RuningMeanStd`**: 观测归一化模块

## 📊 训练监控

所有算法都使用 TensorBoard 记录训练过程：

```bash
tensorboard --logdir=runs/tensorboard
```

## 🎮 测试环境

默认使用 Gymnasium 的 `LunarLander-v3` 环境：
- **离散版本**: 4 个离散动作 (DQN)
- **连续版本**: 2 维连续动作 (DDPG, TD3, SAC)

## 📖 学习建议

1. **入门**: 从 `DQN` 开始，理解 Q-Learning 和 Experience Replay
2. **进阶**: 学习 `DDPG`，理解 Actor-Critic 架构和连续动作空间处理
3. **深入**: 比较 `TD3` 和 `SAC` 对 DDPG 的改进

## 🤔 学习思考题

以下是学习完代码后值得思考的问题：

### 1. 观测归一化 (Observation Normalization)

**问题**: 使用观测归一化和不使用有什么区别？

**思考要点**:
- 不同特征的量纲差异（如位置 vs 速度）会如何影响梯度
- 归一化后神经网络的收敛速度有何变化
- 哪些环境更需要归一化？（提示：观察各特征的数值范围）
- `RuningMeanStd` 使用在线统计 vs 预计算统计的区别

### 2. 激活函数选择 (ReLU vs Tanh)

**问题**: 使用 ReLU 和 Tanh 作为激活函数，对训练效果有什么影响？

**核心观点**: 对于 LunarLander 这类**输入是连续数值**的场景，Tanh 通常是更好的选择。

**原因分析**:
- **负值处理**: 连续控制任务的观测值（位置、速度、角度等）通常包含负值，Tanh 输出范围 [-1, 1] 能保留负值信息
- **ReLU 的问题**: ReLU 将所有负值输出为 0，对负值特征"视而不见"
- **神经元死亡 (Dying ReLU)**: 当输入持续为负时，ReLU 神经元梯度为 0，永久"死亡"无法恢复
- **Actor 输出层**: 动作通常需要在 [-1, 1] 范围内，Tanh 天然匹配

**对比**:
| 特性 | ReLU | Tanh |
|------|------|------|
| 输出范围 | [0, +∞) | [-1, 1] |
| 负值处理 | ❌ 全部变为 0 | ✅ 保留负值 |
| 神经元死亡 | ⚠️ 容易发生 | ✅ 不会发生 |
| 适用场景 | 图像分类等 | 连续控制任务 |

**实验建议**: 将 `models/networks.py` 中的 `nn.Tanh()` 改为 `nn.ReLU()`，观察训练是否出现 loss 不下降或策略退化

### 3. 算法差异对训练结果的影响

**问题**: 不同训练方法对训练结果的影响是什么？算法的哪些设计会导致结果变化？

**关键因素对比**:

| 算法 | 关键改进 | 对结果的影响 |
|------|----------|--------------|
| DQN → Double DQN | 使用在线网络选择动作 | 减少 Q 值过估计 |
| DDPG → TD3 | 双 Critic + 延迟更新 | 更稳定的策略学习 |
| TD3 → SAC | 最大熵 + 自动温度调节 | 更好的探索，更鲁棒 |

**思考要点**:
- 目标网络更新频率 (`tau`) 如何影响稳定性和学习速度
- 探索噪声（ε-greedy vs 高斯噪声 vs 熵正则化）的优缺点
- 为什么 TD3 和 SAC 使用双 Critic？（提示：Q 值过估计）

### 4. 超参数影响

**问题**: 学习率和 batch size 等参数对训练结果有什么影响？

**核心超参数分析**:

| 参数 | 过大的影响 | 过小的影响 |
|------|-----------|-----------|
| **学习率 (lr)** | 不稳定，震荡 | 收敛过慢 |
| **批次大小 (batch_size)** | 梯度估计准确但更新慢 | 梯度噪声大，可能更好泛化 |
| **折扣因子 (gamma)** | 更关注长期回报 | 短视，难学长期任务 |
| **目标网络更新 (tau)** | 跟踪太快，不稳定 | 跟踪太慢，学习效率低 |
| **经验池大小 (rb_size)** | 样本多样但可能过时 | 样本相关性高 |

**实验建议**:
- 尝试将学习率改为 10 倍或 0.1 倍，观察 TensorBoard 曲线
- 比较 batch_size = 32 vs 256 的训练稳定性
- 调整 gamma = 0.9 vs 0.999 在不同任务上的表现

## 📝 参考论文

> 建议直接找对应视频学习，代码实现参考本仓库

- DQN: [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602)
- DDPG: [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971)
- TD3: [Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477)
- SAC: [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL](https://arxiv.org/abs/1801.01290)
