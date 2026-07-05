"""一键基准测试 --- 在相同的任务流下对比所有调度算法"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import argparse
import random
import time
import numpy as np
import pandas as pd
import simpy

from agv_sim.config import Config
from agv_sim.environment import AGVEnvironment
from agv_sim.metrics import MetricsCollector
from algorithms.greedy import GreedyScheduler, RandomScheduler
from algorithms.genetic import GeneticScheduler
from algorithms.aco import ACOScheduler


def generate_task_set(num_tasks: int, grid_size: int, seed: int) -> list:
    """预生成一批任务，确保所有算法使用相同的任务"""
    rng = random.Random(seed)
    tasks = []
    for i in range(num_tasks):
        sx, sy = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
        ex, ey = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
        tasks.append({
            "id": i + 1,
            "start": (sx, sy),
            "end": (ex, ey),
            "weight": 1.0,
        })
    return tasks


def run_simulation(scheduler, task_set: list, seed: int,
                   sim_duration: float = 200.0) -> pd.DataFrame:
    """运行单次仿真，返回完成任务的 DataFrame"""
    random.seed(seed)
    np.random.seed(seed)

    env = simpy.Environment()
    agv_env = AGVEnvironment(env, scheduler=scheduler)
    env.process(agv_env.dispatch())

    # 批量添加任务（按固定间隔）
    def task_stream():
        for task in task_set:
            yield env.timeout(random.expovariate(Config.TASK_ARRIVAL_RATE))
            agv_env.add_task(task["start"], task["end"], task["weight"])

    env.process(task_stream())
    env.run(until=sim_duration)

    return pd.DataFrame(agv_env.completed_tasks)


def run_benchmark(runs: int = 3, tasks: int = 50, grid_size: int = 10,
                  task_rate: float = 0.5, sim_duration: float = 200.0,
                  seed_base: int = 42):
    """运行完整基准测试"""

    Config.GRID_WIDTH = grid_size
    Config.GRID_HEIGHT = grid_size
    Config.TOTAL_TASKS = tasks
    Config.TASK_ARRIVAL_RATE = task_rate
    Config.SIM_DURATION = sim_duration

    print("=" * 70)
    print(f"  AGV 调度算法基准测试")
    print(f"  AGV: {Config.NUM_AGVS} | 任务: {tasks} | 地图: {grid_size}x{grid_size}")
    print(f"  到达率: {task_rate} | 运行次数: {runs} | 仿真时长: {sim_duration} min")
    print("=" * 70)

    # 预生成任务集
    task_sets = [generate_task_set(tasks, grid_size, seed_base + i * 100) for i in range(runs)]

    # 要测试的算法
    algorithms = [
        ("Random", RandomScheduler()),
        ("Greedy", GreedyScheduler()),
        ("GA", GeneticScheduler(pop_size=50, generations=80)),
        ("ACO", ACOScheduler(num_agvs=Config.NUM_AGVS)),
    ]

    all_results = {}

    for algo_name, scheduler in algorithms:
        print(f"\n--- {algo_name} ---")
        algo_results = []

        for run_idx in range(runs):
            # GA 需要预先优化
            if isinstance(scheduler, GeneticScheduler):
                scheduler.optimize(task_sets[run_idx], Config.NUM_AGVS)

            start_t = time.time()
            df = run_simulation(scheduler, task_sets[run_idx],
                                seed_base + run_idx * 100, sim_duration)
            elapsed = time.time() - start_t

            metrics = MetricsCollector.summary(df)
            if metrics:
                metrics["algorithm"] = algo_name
                metrics["run"] = run_idx + 1
                metrics["wall_time"] = round(elapsed, 2)
                algo_results.append(metrics)

            print(f"  Run {run_idx + 1}: 完成 {len(df)} 任务, "
                  f"平均周转 {metrics.get('avg_turnaround', 'N/A')} min, "
                  f"耗时 {elapsed:.2f}s")

        all_results[algo_name] = algo_results

    # ---- 汇总报告 ----
    print("\n" + "=" * 70)
    print("  对比报告")
    print("=" * 70)

    summary_rows = []
    for algo_name, runs_data in all_results.items():
        if not runs_data:
            continue

        avg_values = {}
        keys = ["avg_turnaround", "max_turnaround", "p50_turnaround",
                "p90_turnaround", "p95_turnaround", "throughput", "wall_time"]
        for key in keys:
            vals = [r.get(key, 0) for r in runs_data if r.get(key) is not None]
            avg_values[key] = round(np.mean(vals), 2) if vals else 0

        avg_values["algorithm"] = algo_name
        avg_values["runs"] = len(runs_data)
        summary_rows.append(avg_values)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.set_index("algorithm")

    # 找出最佳算法（平均周转最小）
    if "avg_turnaround" in summary_df.columns:
        best_algo = summary_df["avg_turnaround"].idxmin()
        best_value = summary_df["avg_turnaround"].min()
        print(f"\n最佳算法: {best_algo} (平均周转 {best_value} min)")

    try:
        print("\n" + summary_df.to_markdown())
    except Exception:
        print("\n" + summary_df.to_string())

    # 输出 CSV
    csv_path = f"benchmark_results_{int(time.time())}.csv"
    summary_df.to_csv(csv_path)
    print(f"\n结果已保存至: {csv_path}")

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="AGV Scheduling Benchmark")
    parser.add_argument("--runs", type=int, default=3, help="每种算法运行次数")
    parser.add_argument("--tasks", type=int, default=50, help="每次运行的任务数")
    parser.add_argument("--grid", type=int, default=10, help="地图尺寸")
    parser.add_argument("--rate", type=float, default=0.5, help="任务到达率")
    parser.add_argument("--duration", type=float, default=200.0, help="仿真时长")
    parser.add_argument("--seed", type=int, default=42, help="基础随机种子")

    args = parser.parse_args()
    run_benchmark(
        runs=args.runs,
        tasks=args.tasks,
        grid_size=args.grid,
        task_rate=args.rate,
        sim_duration=args.duration,
        seed_base=args.seed,
    )


if __name__ == "__main__":
    main()
