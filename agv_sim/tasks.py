"""任务生成器 —— 泊松到达流与批量任务生成"""

import random
import simpy
from agv_sim.config import Config


class TaskGenerator:
    """向环境按泊松过程生成搬运任务"""

    def __init__(self, env: simpy.Environment, agv_env: "AGVEnvironment"):
        self.env = env
        self.agv_env = agv_env

    def poisson_stream(self, total: int = None, rate: float = None):
        """
        泊松到达任务流。
        - total:  任务总数
        - rate:   平均到达率 λ (任务/min)
        """
        total = total or Config.TOTAL_TASKS
        rate = rate or Config.TASK_ARRIVAL_RATE
        for _ in range(total):
            yield self.env.timeout(random.expovariate(rate))
            sx, sy = random.randint(0, Config.GRID_WIDTH - 1), random.randint(0, Config.GRID_HEIGHT - 1)
            ex, ey = random.randint(0, Config.GRID_WIDTH - 1), random.randint(0, Config.GRID_HEIGHT - 1)
            self.agv_env.add_task((sx, sy), (ex, ey))

    def batch_generate(self, tasks: list[tuple[tuple, tuple, float]]):
        """
        按列表批量添加任务。
        tasks: [((sx, sy), (ex, ey), weight), ...]
        """
        for (start, end), weight in tasks:
            self.agv_env.add_task(start, end, weight)

    def fixed_interval_stream(self, total: int = None, interval: float = 2.0):
        """固定间隔生成任务（用于可复现对比）"""
        total = total or Config.TOTAL_TASKS
        for _ in range(total):
            yield self.env.timeout(interval)
            sx, sy = random.randint(0, Config.GRID_WIDTH - 1), random.randint(0, Config.GRID_HEIGHT - 1)
            ex, ey = random.randint(0, Config.GRID_WIDTH - 1), random.randint(0, Config.GRID_HEIGHT - 1)
            self.agv_env.add_task((sx, sy), (ex, ey))
