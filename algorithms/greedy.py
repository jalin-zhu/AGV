"""贪心调度器 —— 选择距离任务起点最近的空闲 AGV"""

import random
from algorithms.base import BaseScheduler


class GreedyScheduler(BaseScheduler):
    """最近邻贪心调度"""

    def __init__(self):
        super().__init__(name="Greedy")

    def select_agv(self, task: dict, idle_agvs: list) -> object:
        def manhattan(agv):
            return abs(agv.x - task["start"][0]) + abs(agv.y - task["start"][1])

        return min(idle_agvs, key=manhattan)


class RandomScheduler(BaseScheduler):
    """随机调度（作为下界基准）"""

    def __init__(self):
        super().__init__(name="Random")

    def select_agv(self, task: dict, idle_agvs: list) -> object:
        return random.choice(idle_agvs)
