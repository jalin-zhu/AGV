"""Gymnasium 兼容环境 —— 将 SimPy AGV 仿真封装为 RL 训练环境"""

import random
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import simpy

from agv_sim.config import Config
from agv_sim.environment import AGV, AGVEnvironment
from algorithms.greedy import GreedyScheduler
from algorithms.base import BaseScheduler


class DummyScheduler(BaseScheduler):
    """RL 环境内部使用的占位调度器 —— 实际调度由 RL agent 控制"""
    def __init__(self):
        super().__init__(name="RL_Stub")
    def select_agv(self, task, idle_agvs):
        return idle_agvs[0]  # 由 env.step 覆盖


class AGVSchedulingEnv(gym.Env):
    """
    AGV 调度 RL 环境。

    Observation: [agv0_x, agv0_y, agv0_battery, agv0_idle,
                   agv1_x, ...,
                   task_sx, task_sy, task_ex, task_ey]
    Action: 选择第 k 个空闲 AGV 执行队首任务 (0..num_agvs-1 mapping to idle list)
    Reward: -turnaround (鼓励更快完成)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.num_agvs = Config.NUM_AGVS

        # 观测: 每个 AGV 4 个特征 + 任务 4 个特征
        obs_dim = self.num_agvs * 4 + 4
        self.observation_space = spaces.Box(
            low=-1.0, high=100.0, shape=(obs_dim,), dtype=np.float32
        )
        # 动作: 从待选总 AGV 中选（运行时 mask 不可用的）
        self.action_space = spaces.Discrete(self.num_agvs)

        self._sim_env: simpy.Environment | None = None
        self._agv_env: AGVEnvironment | None = None
        self._current_task: dict | None = None
        self._task_list: list[dict] = []
        self._completed_count = 0

    def _get_obs(self) -> np.ndarray:
        """构建观测向量"""
        obs = []
        for agv in self._agv_env.agvs:
            obs.extend([
                agv.x / Config.GRID_WIDTH,
                agv.y / Config.GRID_HEIGHT,
                agv.battery,
                1.0 if agv.is_idle else 0.0,
            ])
        if self._current_task:
            obs.extend([
                self._current_task["start"][0] / Config.GRID_WIDTH,
                self._current_task["start"][1] / Config.GRID_HEIGHT,
                self._current_task["end"][0] / Config.GRID_WIDTH,
                self._current_task["end"][1] / Config.GRID_HEIGHT,
            ])
        else:
            obs.extend([0.0, 0.0, 0.0, 0.0])
        return np.array(obs, dtype=np.float32)

    def _generate_task_batch(self):
        """预生成一批任务"""
        self._task_list = []
        for i in range(Config.TOTAL_TASKS):
            sx, sy = random.randint(0, Config.GRID_WIDTH - 1), random.randint(0, Config.GRID_HEIGHT - 1)
            ex, ey = random.randint(0, Config.GRID_WIDTH - 1), random.randint(0, Config.GRID_HEIGHT - 1)
            self._task_list.append({
                "id": i + 1,
                "start": (sx, sy),
                "end": (ex, ey),
                "weight": 1.0,
                "release_time": 0.0,   # 将在添加时设置
            })

    def _advance_sim(self, until: float = None) -> bool:
        """
        推进仿真到下一个决策点（有空闲 AGV 且队列有任务）。
        返回 True 表示有可用动作，False 表示仿真结束。
        """
        if until is None:
            until = Config.SIM_DURATION

        while self._sim_env.peek() < until:
            # 检查是否有空闲 AGV 和待处理任务
            if self._agv_env.task_queue and any(a.is_idle for a in self._agv_env.agvs):
                return True
            # 逐步推进
            step_to = self._sim_env.peek() + Config.DISPATCH_INTERVAL
            if step_to > until:
                return False
            self._sim_env.run(until=step_to)
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._sim_env = simpy.Environment()
        self._agv_env = AGVEnvironment(self._sim_env, scheduler=DummyScheduler())
        self._completed_count = 0
        self._current_task = None

        # 预生成任务
        self._generate_task_batch()
        self._agv_env.task_queue = self._task_list[:]
        self._agv_env._task_counter = len(self._task_list)

        # 推进到第一个决策点
        has_action = self._advance_sim()
        self._current_task = self._agv_env.task_queue[0] if self._agv_env.task_queue else None

        return self._get_obs(), {"has_action": has_action}

    def step(self, action: int):
        """
        执行动作：从空闲 AGV 列表中选择第 action 个（取模映射）。
        """
        idle_agvs = [a for a in self._agv_env.agvs if a.is_idle]
        if not idle_agvs or not self._agv_env.task_queue:
            return self._get_obs(), 0.0, True, False, {}

        # 将 action 映射到空闲列表
        agv_idx = action % len(idle_agvs)
        chosen_agv = idle_agvs[agv_idx]

        task = self._agv_env.task_queue.pop(0)
        task["release_time"] = self._sim_env.now

        # 启动任务执行
        self._sim_env.process(chosen_agv.execute_task(task))

        prev_completed = len(self._agv_env.completed_tasks)

        # 推进到下一个决策点
        has_action = self._advance_sim()

        # 计算奖励
        new_completed = len(self._agv_env.completed_tasks)
        turnaround = 0.0
        for ct in self._agv_env.completed_tasks[prev_completed:new_completed]:
            turnaround += ct["turnaround"]

        reward = -max(turnaround, 0.1)   # 负的周转时间
        if new_completed == prev_completed:
            reward = 0.0   # 未完成（任务可能还在执行中）

        terminated = not has_action
        truncated = self._sim_env.now >= Config.SIM_DURATION

        self._current_task = self._agv_env.task_queue[0] if self._agv_env.task_queue else None

        return self._get_obs(), reward, terminated or truncated, truncated, {
            "completed": len(self._agv_env.completed_tasks),
            "turnaround": turnaround,
        }

    def render(self):
        pass

    def close(self):
        pass
