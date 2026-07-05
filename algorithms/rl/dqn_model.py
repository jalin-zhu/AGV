"""DQN 模型定义与 Agent 封装 —— 基于 Tianshou"""

import os
import numpy as np
import torch
import torch.nn as nn
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net.common import Net

from algorithms.rl.env_wrapper import AGVSchedulingEnv
from agv_sim.config import Config


MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


class DQNAgent:
    """DQN 训练与推理封装"""

    def __init__(self, state_dim: int = None, action_dim: int = None,
                 hidden_sizes: tuple = (256, 128, 64)):
        self.state_dim = state_dim or (Config.NUM_AGVS * 4 + 4)
        self.action_dim = action_dim or Config.NUM_AGVS
        self.hidden_sizes = hidden_sizes
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model: Net | None = None
        self.policy: DQNPolicy | None = None

    def build_network(self) -> Net:
        """构建 Q 网络"""
        self.model = Net(
            state_shape=self.state_dim,
            action_shape=self.action_dim,
            hidden_sizes=self.hidden_sizes,
            device=self.device,
        ).to(self.device)
        return self.model

    def build_policy(self, net: Net = None, **kwargs) -> DQNPolicy:
        """创建 DQN 策略"""
        if net is None:
            net = self.build_network()

        optim = torch.optim.Adam(net.parameters(), lr=kwargs.get("lr", 1e-3))

        self.policy = DQNPolicy(
            model=net,
            optim=optim,
            discount_factor=kwargs.get("gamma", 0.99),
            estimation_step=kwargs.get("n_step", 3),
            target_update_freq=kwargs.get("target_update_freq", 320),
            action_space=kwargs.get("action_space", None),
        )
        return self.policy

    def train(self, episodes: int = 200, buffer_size: int = 20000,
              batch_size: int = 64, **kwargs) -> dict:
        """训练 DQN 模型"""
        # 创建环境
        def make_env():
            return AGVSchedulingEnv()

        train_envs = DummyVectorEnv([make_env for _ in range(1)])
        test_envs = DummyVectorEnv([make_env for _ in range(1)])

        # 设置 action_space
        env = make_env()
        action_space = env.action_space

        # 构建网络和策略
        net = self.build_network()
        policy = self.build_policy(net, action_space=action_space, **kwargs)

        # Replay Buffer
        buf = VectorReplayBuffer(buffer_size, len(train_envs))

        # Collector
        train_collector = Collector(policy, train_envs, buf, exploration_noise=True)
        test_collector = Collector(policy, test_envs, exploration_noise=False)

        # 训练器
        result = OffpolicyTrainer(
            policy=policy,
            train_collector=train_collector,
            test_collector=test_collector,
            max_epoch=kwargs.get("max_epoch", 20),
            step_per_epoch=kwargs.get("step_per_epoch", 1000),
            step_per_collect=kwargs.get("step_per_collect", 100),
            episode_per_test=kwargs.get("episode_per_test", 5),
            batch_size=batch_size,
            update_per_step=kwargs.get("update_per_step", 0.1),
            test_in_train=False,
        ).run()

        # 保存模型
        self.save()
        return result

    def save(self, path: str = None):
        """保存模型"""
        if path is None:
            path = os.path.join(MODEL_DIR, "dqn_policy.pth")
        if self.policy is not None:
            torch.save(self.policy.state_dict(), path)

    def load(self, path: str = None):
        """加载模型"""
        if path is None:
            path = os.path.join(MODEL_DIR, "dqn_policy.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")

        self.build_network()
        self.build_policy(self.model)
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(state_dict)
        self.policy.eval()

    def predict(self, obs: np.ndarray) -> int:
        """单步推理 —— 返回动作索引"""
        if self.policy is None:
            raise RuntimeError("Model not loaded. Call load() or train() first.")

        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            act = self.policy(obs_tensor)
            # act is a Batch object
            if hasattr(act, "act"):
                action = act.act[0].item()
            else:
                action = int(act[0])
        return action


class RLPolicyScheduler:
    """
    将训练好的 DQN Agent 包装为调度器接口，
    可在 AGVEnvironment 中直接使用。
    """

    def __init__(self, agent: DQNAgent = None, model_path: str = None):
        self.name = "DQN_RL"
        self.agent = agent or DQNAgent()
        if model_path:
            self.agent.load(model_path)
        elif agent is None:
            # 尝试加载默认模型
            default_path = os.path.join(MODEL_DIR, "dqn_policy.pth")
            if os.path.exists(default_path):
                self.agent.load(default_path)

    def select_agv(self, task: dict, idle_agvs: list) -> object:
        """构建观测向量并推理选择 AGV"""
        if not idle_agvs:
            from algorithms.greedy import GreedyScheduler
            return GreedyScheduler().select_agv(task, idle_agvs)

        # 构建观测（简化版：只考虑当前环境和任务）
        obs = np.zeros(Config.NUM_AGVS * 4 + 4, dtype=np.float32)

        for i in range(Config.NUM_AGVS):
            offset = i * 4
            obs[offset] = 0.0   # position x (unknown from this context)
            obs[offset + 1] = 0.0
            obs[offset + 2] = 1.0   # battery
            obs[offset + 3] = 0.0   # idle flag

        # 更新实际 AGV 状态
        for agv in idle_agvs:
            i = agv.id
            if i < Config.NUM_AGVS:
                offset = i * 4
                obs[offset] = agv.x / Config.GRID_WIDTH
                obs[offset + 1] = agv.y / Config.GRID_HEIGHT
                obs[offset + 2] = agv.battery
                obs[offset + 3] = 1.0   # is_idle

        offset = Config.NUM_AGVS * 4
        obs[offset] = task["start"][0] / Config.GRID_WIDTH
        obs[offset + 1] = task["start"][1] / Config.GRID_HEIGHT
        obs[offset + 2] = task["end"][0] / Config.GRID_WIDTH
        obs[offset + 3] = task["end"][1] / Config.GRID_HEIGHT

        try:
            action = self.agent.predict(obs)
            # 映射到空闲 AGV
            idx = action % len(idle_agvs)
            return idle_agvs[idx]
        except Exception:
            # fallback
            def manhattan(agv):
                return abs(agv.x - task["start"][0]) + abs(agv.y - task["start"][1])
            return min(idle_agvs, key=manhattan)
