"""蚁群算法调度器 —— 基于信息素的任务-AGV 分配优化"""

import random
import numpy as np
from algorithms.base import BaseScheduler
from agv_sim.config import Config


class ACOScheduler(BaseScheduler):
    """
    蚁群优化调度：维护任务-AGV 分配信息素矩阵。
    每次面临调度决策时，按信息素浓度与启发式因子概率选择 AGV。
    """

    def __init__(self, num_agvs: int = None, alpha: float = 1.0, beta: float = 2.0,
                 evaporation: float = 0.1, q0: float = 0.5):
        super().__init__(name="AntColony")
        self.num_agvs = num_agvs or Config.NUM_AGVS
        self.alpha = alpha          # 信息素权重
        self.beta = beta            # 启发式权重
        self.evaporation = evaporation  # 信息素蒸发率
        self.q0 = q0                # 探索/利用平衡

        # 信息素矩阵: (agv_idx, task_type)，task_type 简化为按距离分桶
        self.pheromone = np.ones((self.num_agvs, 10)) * 0.1

        # 统计过往表现
        self._task_count = 0
        self._agv_performance: dict[int, list[float]] = {i: [] for i in range(self.num_agvs)}

    def select_agv(self, task: dict, idle_agvs: list) -> object:
        """按转移概率选择 AGV"""
        if len(idle_agvs) == 1:
            return idle_agvs[0]

        # 计算每个可选 AGV 的概率
        probs = []
        for agv in idle_agvs:
            tau = self._get_pheromone(agv.id, task)      # 信息素
            eta = self._heuristic(agv, task)               # 启发式因子
            prob = (tau ** self.alpha) * (eta ** self.beta)
            probs.append(prob)

        total = sum(probs)
        if total == 0:
            chosen = random.choice(idle_agvs)
        else:
            probs = [p / total for p in probs]
            chosen = random.choices(idle_agvs, weights=probs, k=1)[0]

        self._task_count += 1
        return chosen

    def update_pheromone(self, task: dict, agv_id: int, turnaround: float):
        """
        任务完成后更新信息素。
        - turnaround 越小，奖励越强。
        """
        reward = 1.0 / (turnaround + 0.1)
        task_bucket = self._task_bucket(task)

        # 蒸发
        self.pheromone *= (1 - self.evaporation)

        # 增强选中路径的信息素
        self.pheromone[agv_id, task_bucket] += reward

        # 限制信息素范围
        self.pheromone = np.clip(self.pheromone, 0.01, 10.0)

        # 记录表现
        self._agv_performance[agv_id].append(turnaround)

    def _get_pheromone(self, agv_id: int, task: dict) -> float:
        """获取任务类型对应的信息素浓度"""
        return self.pheromone[agv_id, self._task_bucket(task)]

    def _heuristic(self, agv, task: dict) -> float:
        """启发式因子：距离倒数 + AGV 电池状态"""
        sx, sy = task["start"]
        dist = abs(agv.x - sx) + abs(agv.y - sy)
        dist_factor = 1.0 / (dist + 1.0)

        # 电池充足 → 更倾向使用
        battery_factor = agv.battery

        # 历史平均周转（越小越好）
        hist = self._agv_performance.get(agv.id, [])
        perf_factor = 1.0 / (np.mean(hist) + 0.5) if hist else 1.0

        return dist_factor * 0.5 + battery_factor * 0.3 + perf_factor * 0.2

    def _task_bucket(self, task: dict) -> int:
        """将任务按距离分桶（0-9），用于信息素矩阵索引"""
        sx, sy = task["start"]
        ex, ey = task["end"]
        dist = abs(sx - ex) + abs(sy - ey)
        # 最大距离约为 2 * GRID_SIZE ≈ 24，分10桶
        bucket = min(int(dist / 2.4), 9)
        return bucket

    def get_performance_stats(self) -> dict:
        """返回各 AGV 的历史表现统计"""
        return {
            agv_id: {
                "avg_turnaround": round(np.mean(times), 2) if times else None,
                "total_tasks": len(times),
            }
            for agv_id, times in self._agv_performance.items()
        }
