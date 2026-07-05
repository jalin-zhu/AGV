"""算法对比分析页面 —— 一键运行全部算法基准测试"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import simpy
import random
import numpy as np
import pandas as pd

from agv_sim.config import Config
from agv_sim.environment import AGVEnvironment
from agv_sim.metrics import MetricsCollector
from algorithms.greedy import GreedyScheduler, RandomScheduler
from algorithms.genetic import GeneticScheduler
from algorithms.aco import ACOScheduler
from dashboard.components.charts import radar_chart, box_comparison, timeline_chart

st.set_page_config(page_title="算法对比", page_icon="📊", layout="wide")
st.title("调度算法性能对比")


# ---- 侧边栏 ----
with st.sidebar:
    st.header("对比配置")
    num_runs = st.slider("每种算法运行次数", 1, 10, 3)
    num_tasks = st.slider("每次运行任务数", 20, 100, 50)
    grid_size = st.slider("地图尺寸", 5, 15, 10)
    task_rate = st.slider("任务到达率", 0.2, 1.5, 0.5, step=0.1)
    seed_base = st.number_input("基础种子", 0, 9999, 42)

    # 算法选择
    st.subheader("选择对比算法")
    use_random = st.checkbox("随机 (Random)", value=True)
    use_greedy = st.checkbox("贪心 (Greedy)", value=True)
    use_genetic = st.checkbox("遗传算法 (GA)", value=True)
    use_aco = st.checkbox("蚁群算法 (ACO)", value=True)

    run_btn = st.button("▶ 运行对比", type="primary", use_container_width=True)


def run_one_simulation(scheduler, task_list: list, seed: int, sim_duration: float,
                       num_agvs: int, grid_size: int) -> pd.DataFrame:
    """运行单次仿真"""
    random.seed(seed)
    np.random.seed(seed)

    env = simpy.Environment()
    agv_env = AGVEnvironment(env, scheduler=scheduler)

    env.process(agv_env.dispatch())

    # 按任务列表生成任务（固定到达时间）
    def task_stream():
        rng = random.Random(seed)
        t = 0.0
        for task_data in task_list:
            interval = rng.expovariate(Config.TASK_ARRIVAL_RATE)
            t += interval
            yield env.timeout(interval)
            sx, sy, ex, ey = task_data
            agv_env.add_task((sx, sy), (ex, ey))

    env.process(task_stream())
    env.run(until=sim_duration)

    return pd.DataFrame(agv_env.completed_tasks)


if run_btn:
    # 更新配置
    Config.NUM_AGVS = 3
    Config.GRID_WIDTH = grid_size
    Config.GRID_HEIGHT = grid_size
    Config.TOTAL_TASKS = num_tasks
    Config.TASK_ARRIVAL_RATE = task_rate
    Config.SIM_DURATION = 300.0

    # 预生成任务集（保证公平对比）
    task_sets = []
    for r in range(num_runs):
        rng = random.Random(seed_base + r * 100)
        tasks = []
        for _ in range(num_tasks):
            sx, sy = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
            ex, ey = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
            tasks.append((sx, sy, ex, ey))
        task_sets.append(tasks)

    # 要运行的算法
    algorithms_to_run = []
    if use_random:
        algorithms_to_run.append(("Random", RandomScheduler()))
    if use_greedy:
        algorithms_to_run.append(("Greedy", GreedyScheduler()))
    if use_genetic:
        ga = GeneticScheduler(pop_size=40, generations=60)
        algorithms_to_run.append(("GA", ga))
    if use_aco:
        algorithms_to_run.append(("ACO", ACOScheduler(num_agvs=3)))

    if not algorithms_to_run:
        st.warning("请至少选择一个算法！")
    else:
        results = {name: [] for name, _ in algorithms_to_run}
        all_dfs = {}

        progress = st.progress(0)
        total_runs = len(algorithms_to_run) * num_runs
        current_run = 0

        for algo_name, scheduler in algorithms_to_run:
            st.write(f"### 运行 {algo_name} ...")

            for run_idx in range(num_runs):
                current_run += 1
                progress.progress(current_run / total_runs)

                seed = seed_base + run_idx * 100

                # GA 预优化
                if isinstance(scheduler, GeneticScheduler):
                    pre_tasks = [{"id": i + 1, "start": (t[0], t[1]),
                                  "end": (t[2], t[3]), "weight": 1.0}
                                 for i, t in enumerate(task_sets[run_idx])]
                    scheduler.optimize(pre_tasks, Config.NUM_AGVS)

                df = run_one_simulation(
                    scheduler, task_sets[run_idx], seed,
                    Config.SIM_DURATION, Config.NUM_AGVS, grid_size
                )
                results[algo_name].append(df)
                st.write(f"  第 {run_idx + 1}/{num_runs} 次: "
                         f"完成 {len(df)} 任务, "
                         f"平均周转 {df['turnaround'].mean():.2f} min")

            all_dfs[algo_name] = pd.concat(results[algo_name], ignore_index=True)

        progress.progress(1.0)
        st.success("对比完成！")

        # ---- 汇总表格 ----
        st.subheader("性能汇总")
        summary_rows = []
        for algo_name in results:
            agg = []
            metrics_list = [MetricsCollector.summary(df) for df in results[algo_name]]
            if metrics_list:
                avg_metrics = {}
                for key in metrics_list[0]:
                    vals = [m[key] for m in metrics_list if m.get(key) is not None]
                    avg_metrics[key] = round(np.mean(vals), 2) if vals else 0
                avg_metrics["算法"] = algo_name
                summary_rows.append(avg_metrics)

        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            summary_df = summary_df.set_index("算法")
            st.dataframe(summary_df, use_container_width=True)

        # ---- 箱线图 ----
        st.subheader("周转时间分布")
        box_data = {}
        for algo_name in results:
            all_turnarounds = []
            for df in results[algo_name]:
                all_turnarounds.extend(df["turnaround"].tolist())
            if all_turnarounds:
                box_data[algo_name] = all_turnarounds

        fig_box = box_comparison(box_data, "各算法周转时间分布对比")
        st.plotly_chart(fig_box, use_container_width=True)

        # ---- 雷达图 ----
        st.subheader("综合性能雷达图")
        radar_data = {}
        for algo_name in results:
            all_metrics = [MetricsCollector.summary(df) for df in results[algo_name]
                          if not df.empty]
            if all_metrics:
                radar_data[algo_name] = {
                    "平均周转\n(归一化倒数)": round(1.0 / (max(np.mean([m["avg_turnaround"] for m in all_metrics]), 0.1)), 3),
                    "P95周转\n(归一化倒数)": round(1.0 / (max(np.mean([m["p95_turnaround"] for m in all_metrics]), 0.5)), 3),
                    "吞吐量": round(np.mean([m["throughput"] for m in all_metrics]), 3),
                    "稳定性\n(1/std)": round(1.0 / (max(np.mean([m["std_turnaround"] for m in all_metrics]), 0.5)), 3),
                }

        # 归一化到 [0,1]
        if radar_data:
            all_max = {}
            for key in next(iter(radar_data.values())):
                all_max[key] = max(v.get(key, 0) for v in radar_data.values()) or 1.0
            for algo in radar_data:
                for key in radar_data[algo]:
                    radar_data[algo][key] = radar_data[algo][key] / all_max[key]

            fig_radar = radar_chart(radar_data, "算法综合性能雷达图")
            st.plotly_chart(fig_radar, use_container_width=True)

        # ---- 时间线 ----
        st.subheader("任务完成时间线")
        for algo_name, df_agg in all_dfs.items():
            st.write(f"**{algo_name}**")
            fig_tl = timeline_chart(df_agg, f"{algo_name} - 任务完成时间线")
            st.plotly_chart(fig_tl, use_container_width=True)
