"""遗传算法调度器 —— 演化最优任务分配序列"""

import random
import numpy as np
from algorithms.base import BaseScheduler
from agv_sim.config import Config


class GeneticScheduler(BaseScheduler):
    """
    遗传算法批量调度：在仿真开始前对已知任务队列进行全局优化。
    用于对比实验——对同一批任务，GA 离线优化后给出分配方案。
    """

    def __init__(self, pop_size: int = 50, generations: int = 100,
                 mutation_rate: float = 0.1, crossover_rate: float = 0.8):
        super().__init__(name="GeneticAlgorithm")
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self._assignment: dict[int, int] = {}   # task_id → agv_index

    def optimize(self, tasks: list[dict], num_agvs: int) -> dict[int, int]:
        """
        对一批任务进行全局 GA 优化。
        - tasks: 任务列表
        - num_agvs: AGV 数量
        返回: {task_id: agv_index} 的分配方案
        """
        n = len(tasks)
        if n == 0:
            return {}

        # 初始化种群：每条染色体是长度为 n 的分配向量 (0..num_agvs-1)
        population = [np.random.randint(0, num_agvs, size=n).tolist() for _ in range(self.pop_size)]

        for gen in range(self.generations):
            # 计算适应度
            fitness = [self._fitness(chrom, tasks, num_agvs) for chrom in population]

            # 精英保留
            elite_idx = np.argmax(fitness)
            new_pop = [population[elite_idx][:]]  # 保留最优

            # 轮盘赌选择 + 交叉 + 变异
            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(population, fitness, k=3)
                p2 = self._tournament_select(population, fitness, k=3)
                if random.random() < self.crossover_rate:
                    c1, c2 = self._two_point_crossover(p1, p2)
                else:
                    c1, c2 = p1[:], p2[:]
                self._mutate(c1, num_agvs)
                self._mutate(c2, num_agvs)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            population = new_pop

        # 最优方案
        best = population[np.argmax([self._fitness(chrom, tasks, num_agvs) for chrom in population])]
        self._assignment = {tasks[i]["id"]: best[i] for i in range(n)}
        return self._assignment

    def _fitness(self, chromosome: list[int], tasks: list[dict], num_agvs: int) -> float:
        """适应度 = 1 / (总makespan估算值 + 1)，越大越好"""
        makespan = self._estimate_makespan(chromosome, tasks, num_agvs)
        return 1.0 / (makespan + 1.0)

    def _estimate_makespan(self, chromosome: list[int], tasks: list[dict], num_agvs: int) -> float:
        """快速估算完工时间（简化版仿真）"""
        agv_positions = [(0, 0)] * num_agvs      # 假设 AGV 初始都在原点
        agv_busy_until = [0.0] * num_agvs
        max_time = 0.0

        for i, task in enumerate(tasks):
            agv_idx = chromosome[i]
            sx, sy = task["start"]
            ex, ey = task["end"]

            # 空驶距离
            px, py = agv_positions[agv_idx]
            travel_dist = abs(px - sx) + abs(py - sy)
            travel_time = travel_dist * Config.MOVE_SPEED

            # 任务执行时间
            task_dist = abs(sx - ex) + abs(sy - ey)
            task_time = task_dist * Config.MOVE_SPEED + Config.LOAD_TIME + Config.UNLOAD_TIME

            start_time = agv_busy_until[agv_idx]
            finish_time = start_time + travel_time + task_time
            agv_busy_until[agv_idx] = finish_time
            agv_positions[agv_idx] = (ex, ey)
            max_time = max(max_time, finish_time)

        return max_time

    def _tournament_select(self, population, fitness, k=3):
        """锦标赛选择"""
        idx = random.sample(range(len(population)), k)
        best_i = max(idx, key=lambda i: fitness[i])
        return population[best_i][:]

    def _two_point_crossover(self, p1, p2):
        """两点交叉"""
        n = len(p1)
        if n < 3:
            return p1[:], p2[:]
        a, b = sorted(random.sample(range(n), 2))
        c1 = p1[:a] + p2[a:b] + p1[b:]
        c2 = p2[:a] + p1[a:b] + p2[b:]
        return c1, c2

    def _mutate(self, chrom, num_agvs):
        """随机变异：每个基因位以 mutation_rate 概率随机变更为另一个 AGV"""
        for i in range(len(chrom)):
            if random.random() < self.mutation_rate:
                choices = [v for v in range(num_agvs) if v != chrom[i]]
                if choices:
                    chrom[i] = random.choice(choices)

    # ---- 在线调度接口（逐任务决策） ----
    def select_agv(self, task: dict, idle_agvs: list) -> object:
        """在线模式：按 GA 训练结果分配，否则退化为贪心"""
        if task["id"] in self._assignment:
            target_idx = self._assignment[task["id"]]
            for agv in idle_agvs:
                if agv.id == target_idx:
                    return agv
        # 回退贪心
        def manhattan(agv):
            return abs(agv.x - task["start"][0]) + abs(agv.y - task["start"][1])
        return min(idle_agvs, key=manhattan)
