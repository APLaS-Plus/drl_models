import os
from pathlib import Path

import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

class RuningMeanStd(nn.Module):
    def __init__(self, shape, epsilon=1e-5):
        super(RuningMeanStd, self).__init__()
        self.shape = shape
        self.epsilon = epsilon

        self.register_buffer('count', torch.tensor(data=epsilon, dtype=torch.float64))
        self.register_buffer('mean', torch.zeros(size=(shape,), dtype=torch.float64))
        self.register_buffer('var', torch.ones(size=(shape,), dtype=torch.float64))

    def update(self, x):
        batch_mean = torch.mean(x, dim=0)
        batch_var = torch.var(x, dim=0, unbiased=False)
        batch_count = x.size(0)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total_count

        m2 = self.var * self.count + batch_var * batch_count + torch.square(delta) * self.count * batch_count / total_count

        self.var = m2 / total_count
        self.count = total_count

    def forward(self, x, should_update = False):
        x = torch.tensor(data=x, dtype=torch.float64)
        if should_update:
            self.update(x)

        result = (x - self.mean.to(x.device).to(x.dtype)) / torch.sqrt(self.var.to(x.device).to(x.dtype) + self.epsilon)
        return result.to(torch.float32)

    def save_state_dict(self, path: Path):
        os.makedirs(str(path.parent), exist_ok=True)
        torch.save(self.state_dict(), path)
        

class DQNAgent(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim = (128, 128, 128)):
        super(DQNAgent, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        layers = [nn.Linear(obs_dim, self.hidden_dim[0])]
        for i in range(len(self.hidden_dim) - 1):
            # layers.append(nn.LayerNorm(self.hidden_dim[i]))
            layers.append(nn.Tanh())
            if i != len(self.hidden_dim):
                layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))
        layers.append(nn.Linear(hidden_dim[-1], action_dim))
        
        self.func = nn.Sequential(*layers)
        
        # self.init_parm()

    def forward(self, obs):
        # print(obs.size(-1))
        assert obs.size(-1) == self.obs_dim
        return self.func(obs)

    # def init_parm(self):
    #     for layer in self.func:
    #         if isinstance(layer, (nn.Linear, nn.LayerNorm)):
    #             nn.init.orthogonal_(layer.weight, gain=nn.init.calculate_gain('tanh'))
    #             nn.init.constant_(layer.bias, 0.0)

    def get_action(self, obs):
        with torch.no_grad():
            q = self.forward(torch.Tensor(obs).to(device).to(torch.float32).unsqueeze(0))
            return torch.argmax(q).item()

    def save_state_dict(self, path: Path):
        os.makedirs(str(path.parent), exist_ok=True)
        torch.save(self.state_dict(), path)


class SimpleActor(nn.Module):
    def __init__(self, obs_dim, action_dim, action_high, hidden_dim = (128, 128, 128)):
        super(SimpleActor, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.action_high = action_high

        layers = [nn.Linear(obs_dim, self.hidden_dim[0])]
        for i in range(len(self.hidden_dim) - 1):
            # layers.append(nn.LayerNorm(self.hidden_dim[i]))
            layers.append(nn.Tanh())
            if i != len(self.hidden_dim):
                layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))
        layers.append(nn.Linear(hidden_dim[-1], action_dim))
        layers.append(nn.Tanh())
        
        self.func = nn.Sequential(*layers)

    def forward(self, obs):
        # print(obs.size(-1))
        assert obs.size(-1) == self.obs_dim
        return self.func(obs) * self.action_high

    def get_action(self, obs):
        with torch.no_grad():
            action = self.forward(torch.Tensor(obs).to(device).to(torch.float32).unsqueeze(0))
            return action.cpu().numpy().flatten()

    def save_state_dict(self, path: Path):
        os.makedirs(str(path.parent), exist_ok=True)
        torch.save(self.state_dict(), path)

class StochasticActor(nn.Module):
    def __init__(self, obs_dim, action_dim, action_high, hidden_dim = (128, 128, 128), epsilon=1e-6):
        super(StochasticActor, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.action_high = action_high
        self.epsilon = epsilon
        
        layers = [nn.Linear(obs_dim, self.hidden_dim[0])]
        for i in range(len(self.hidden_dim) - 1):
            # layers.append(nn.LayerNorm(self.hidden_dim[i]))
            layers.append(nn.Tanh())
            if i != len(self.hidden_dim):
                layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))

        self.trunk = nn.Sequential(*layers)
        
        self.fn_mean = nn.Linear(hidden_dim[-1], action_dim)
        self.fn_logstd = nn.Linear(hidden_dim[-1], action_dim)

    def forward(self, obs):
        assert obs.size(-1) == self.obs_dim
        x = self.trunk(obs)
        mean = self.fn_mean(x)
        logstd = self.fn_logstd(x)
        logstd = torch.clamp(logstd, -20, self.action_high)

        return mean, logstd

    def sample(self, obs):
        mean, logstd = self.forward(obs)
        std = torch.exp(logstd)

        dist = torch.distributions.Normal(mean, std)

        x = dist.rsample()

        y = torch.tanh(x)

        action = self.action_high*y

        logprob = dist.log_prob(x)
        logprob = logprob - torch.log(self.action_high * (1 - y.pow(2)) + self.epsilon)
        logprob = logprob.sum(dim=-1, keepdim=True)

        return action, logprob

    def get_action(self, obs):
        with torch.no_grad():
            obs_tensor = torch.Tensor(obs).to(device).to(torch.float32).unsqueeze(0)
            mean, _ = self.forward(obs_tensor)
            action = torch.tanh(mean) * self.action_high 
            return action.cpu().numpy().flatten()

    def save_state_dict(self, path: Path):
        os.makedirs(str(path.parent), exist_ok=True)
        torch.save(self.state_dict(), path)


class Critic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim = (128, 128, 128)):
        super(Critic, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        layers = [nn.Linear(obs_dim + action_dim, self.hidden_dim[0])]
        for i in range(len(self.hidden_dim) - 1):
            # layers.append(nn.LayerNorm(self.hidden_dim[i]))
            layers.append(nn.Tanh())
            if i != len(self.hidden_dim):
                layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))
        layers.append(nn.Linear(hidden_dim[-1], 1))
        
        self.func = nn.Sequential(*layers)

    def forward(self, obs, action):
        # print(obs.size(-1))
        assert obs.size(-1) == self.obs_dim
        assert action.size(-1) == self.action_dim
        x = torch.cat([obs, action], dim=-1)
        return self.func(x)

    def save_state_dict(self, path: Path):
        os.makedirs(str(path.parent), exist_ok=True)
        torch.save(self.state_dict(), path)