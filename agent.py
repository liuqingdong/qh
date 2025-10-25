import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import Tuple
from model import DQNNetwork, DuelingDQN, ReplayBuffer, PrioritizedReplayBuffer


class DQNAgent:
    """
    DQN代理

    实现：
    - Double DQN（减少过高估计）
    - Target Network（稳定训练）
    - Experience Replay（打破数据相关性）
    - Epsilon-Greedy探索策略
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,
        learning_rate: float = 1e-4,
        gamma: float = 0.99998,  # 极度重视长期收益
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,  # 最低保持10%探索率
        epsilon_decay: float = 0.995,
        buffer_size: int = 100000,
        batch_size: int = 64,
        target_update_freq: int = 1000,
        use_dueling: bool = True,
        use_prioritized: bool = True,
        device: str = None
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.use_prioritized = use_prioritized

        # 设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        # 网络
        if use_dueling:
            self.policy_net = DuelingDQN(state_dim, action_dim).to(self.device)
            self.target_net = DuelingDQN(state_dim, action_dim).to(self.device)
        else:
            self.policy_net = DQNNetwork(state_dim, action_dim).to(self.device)
            self.target_net = DQNNetwork(state_dim, action_dim).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # 经验回放
        if use_prioritized:
            self.memory = PrioritizedReplayBuffer(buffer_size)
        else:
            self.memory = ReplayBuffer(buffer_size)

        # Epsilon-greedy参数
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # 统计
        self.steps = 0
        self.episodes = 0
        self.losses = []

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """选择动作（Epsilon-Greedy策略）"""
        if training and random.random() < self.epsilon:
            # 随机探索
            return random.randint(0, self.action_dim - 1)
        else:
            # 贪心策略
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.push(state, action, reward, next_state, done)

    def update(self) -> float:
        """更新网络"""
        if len(self.memory) < self.batch_size:
            return 0.0

        # 采样
        if self.use_prioritized:
            beta = min(1.0, 0.4 + self.steps * (1.0 - 0.4) / 100000)
            states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(
                self.batch_size, beta
            )
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
            weights = torch.ones(self.batch_size).to(self.device)

        # 转换为Tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 计算当前Q值
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 计算目标Q值（Double DQN）
        with torch.no_grad():
            # 使用policy网络选择动作
            next_actions = self.policy_net(next_states).argmax(dim=1)
            # 使用target网络评估Q值
            next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # 计算损失（带权重）
        td_errors = torch.abs(current_q_values - target_q_values)
        loss = (weights * F.smooth_l1_loss(current_q_values, target_q_values, reduction='none')).mean()

        # 更新优先级
        if self.use_prioritized:
            priorities = td_errors.detach().cpu().numpy()
            self.memory.update_priorities(indices, priorities)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # 更新target网络
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # epsilon不在这里衰减，改在episode结束时衰减

        self.losses.append(loss.item())
        return loss.item()

    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
        print(f"Model loaded from {path}")

    def train_episode(self, env) -> Tuple[float, dict]:
        """训练一个回合"""
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            # 选择动作
            action = self.select_action(state, training=True)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 存储经验
            self.store_transition(state, action, reward, next_state, done)

            # 更新网络
            loss = self.update()

            # 更新状态
            state = next_state
            total_reward += reward

        self.episodes += 1

        # 在episode结束时衰减epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        stats = env.get_stats()

        return total_reward, stats

    def evaluate_episode(self, env) -> Tuple[float, dict]:
        """评估一个回合（不训练）"""
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            # 选择动作（贪心策略）
            action = self.select_action(state, training=False)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 更新状态
            state = next_state
            total_reward += reward

        stats = env.get_stats()
        return total_reward, stats


# 导入需要的函数
import torch.nn.functional as F
