"""实时仿真页面 —— 选择算法并运行仿真"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import simpy
import random
import pandas as pd
import numpy as np
import time

from agv_sim.config import Config
from agv_sim.environment import AGVEnvironment
from agv_sim.tasks import TaskGenerator
from agv_sim.metrics import MetricsCollector
from algorithms.greedy import GreedyScheduler, RandomScheduler
from algorithms.genetic import GeneticScheduler
from algorithms.aco import ACOScheduler
from dashboard.components.map_view import render_agv_map, render_turnaround_gantt
from dashboard.components.status_panel import render_status_panel, render_metrics_bar

st.set_page_config(page_title="AGV 实时仿真", page_icon="🚛", layout="wide")
st.title("AGV 实时调度仿真")


# ---- 侧边栏配置 ----
with st.sidebar:
    st.header("仿真配置")

    algo_name = st.selectbox(
        "调度算法",
        ["贪心 (Greedy)", "随机 (Random)", "遗传算法 (GA)", "蚁群算法 (ACO)"],
        index=0,
    )

    num_agvs = st.slider("AGV 数量", 1, 8, Config.NUM_AGVS)
    num_tasks = st.slider("任务总数", 10, 200, Config.TOTAL_TASKS)
    grid_size = st.slider("地图尺寸", 5, 20, Config.GRID_WIDTH)
    task_rate = st.slider("任务到达率 λ", 0.1, 2.0, Config.TASK_ARRIVAL_RATE, step=0.1)
    sim_duration = st.slider("仿真时长 (min)", 50.0, 500.0, Config.SIM_DURATION, step=10.0)
    seed = st.number_input("随机种子", 0, 9999, Config.RANDOM_SEED)

    run_btn = st.button("▶ 启动仿真", type="primary", use_container_width=True)


# ---- 算法工厂 ----
def create_scheduler(name: str):
    if "贪心" in name:
        return GreedyScheduler()
    elif "随机" in name:
        return RandomScheduler()
    elif "遗传" in name:
        return GeneticScheduler(pop_size=50, generations=80)
    elif "蚁群" in name:
        return ACOScheduler(num_agvs=num_agvs)
    return GreedyScheduler()


# ---- 运行仿真 ----
if run_btn:
    # 动态更新 Config
    Config.NUM_AGVS = num_agvs
    Config.GRID_WIDTH = grid_size
    Config.GRID_HEIGHT = grid_size
    Config.TOTAL_TASKS = num_tasks
    Config.TASK_ARRIVAL_RATE = task_rate
    Config.SIM_DURATION = sim_duration
    Config.RANDOM_SEED = seed

    random.seed(seed)
    np.random.seed(seed)

    scheduler = create_scheduler(algo_name)

    # 特殊处理：GA 需要预先优化
    if isinstance(scheduler, GeneticScheduler):
        with st.spinner("遗传算法预优化中..."):
            pre_tasks = []
            rng = random.Random(seed)
            for i in range(num_tasks):
                sx, sy = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
                ex, ey = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
                pre_tasks.append({"id": i + 1, "start": (sx, sy), "end": (ex, ey), "weight": 1.0})
            scheduler.optimize(pre_tasks, num_agvs)
        st.success("GA 优化完成！")

    # 创建仿真环境
    env = simpy.Environment()
    agv_env = AGVEnvironment(env, scheduler=scheduler)

    # 启动调度和任务生成
    env.process(agv_env.dispatch())

    # 使用固定间隔生成任务（可复现）
    def task_stream():
        rng = random.Random(seed)
        for i in range(num_tasks):
            interval = rng.expovariate(task_rate) if task_rate > 0 else 2.0
            yield env.timeout(interval)
            sx, sy = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
            ex, ey = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
            agv_env.add_task((sx, sy), (ex, ey))

    env.process(task_stream())

    # ---- 实时可视化 ----
    map_placeholder = st.empty()
    status_placeholder = st.empty()
    gantt_placeholder = st.empty()

    progress_bar = st.progress(0)
    metrics_placeholder = st.empty()

    # 分段运行以实时刷新
    refresh_interval = 2.0  # 每 2 分钟刷新
    last_refresh = 0.0

    with st.spinner("仿真运行中..."):
        while env.peek() < sim_duration:
            step_to = min(env.peek() + refresh_interval, sim_duration)
            env.run(until=step_to)

            current_time = env.now
            progress_bar.progress(min(current_time / sim_duration, 1.0))

            # 刷新地图
            with map_placeholder.container():
                agv_states = agv_env.get_agv_states()
                fig = render_agv_map(
                    agv_states,
                    completed_tasks=agv_env.completed_tasks,
                    grid_width=grid_size,
                    grid_height=grid_size,
                    task_queue=agv_env.task_queue,
                )
                st.plotly_chart(fig, use_container_width=True, key=f"map_{current_time:.0f}")

            # 刷新状态面板
            with status_placeholder.container():
                render_status_panel(
                    agv_env.get_agv_states(),
                    sim_time=current_time,
                    queue_len=len(agv_env.task_queue),
                    completed=len(agv_env.completed_tasks),
                )

            time.sleep(0.05)  # 给 Streamlit 缓冲时间

    # 确保仿真跑完（while 循环退出时可能还有未完成任务）
    if env.peek() < sim_duration:
        env.run(until=sim_duration)

    # ---- 最终结果 ----
    progress_bar.progress(1.0)

    df = pd.DataFrame(agv_env.completed_tasks)
    metrics = MetricsCollector.summary(df)

    st.success(f"仿真完成！共完成 {len(df)} 个任务")

    # 核心指标
    st.subheader("核心指标")
    metrics_placeholder.empty()
    cols = st.columns(5)
    cols[0].metric("平均周转时间", f"{metrics.get('avg_turnaround', 'N/A')} min")
    cols[1].metric("最大周转时间", f"{metrics.get('max_turnaround', 'N/A')} min")
    cols[2].metric("P90 周转时间", f"{metrics.get('p90_turnaround', 'N/A')} min")
    cols[3].metric("P95 周转时间", f"{metrics.get('p95_turnaround', 'N/A')} min")
    cols[4].metric("吞吐量", f"{metrics.get('throughput', 'N/A')} 任务/min")

    # 甘特图
    st.subheader("任务周转时间分布")
    fig_gantt = render_turnaround_gantt(df)
    st.plotly_chart(fig_gantt, use_container_width=True)

    # 统计数据表
    st.subheader("详细数据")
    st.dataframe(df, use_container_width=True, height=300)
