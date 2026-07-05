"""深度数据分析页面 —— AGV 利用率、电池消耗、任务分析"""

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
from algorithms.greedy import GreedyScheduler
from dashboard.components.charts import utilization_heatmap, battery_curve, timeline_chart
from dashboard.components.map_view import render_agv_map

st.set_page_config(page_title="深度分析", page_icon="📈", layout="wide")
st.title("AGV 系统深度数据分析")


# ---- 侧边栏 ----
with st.sidebar:
    st.header("分析配置")
    num_tasks = st.slider("任务数量", 30, 150, 80)
    grid_size = st.slider("地图尺寸", 8, 16, 12)
    seed = st.number_input("随机种子", 0, 9999, 123)
    run_btn = st.button("▶ 运行分析", type="primary", use_container_width=True)


@st.cache_data
def run_analysis(num_tasks: int, grid_size: int, seed: int):
    """运行一次完整仿真并收集详细数据"""
    random.seed(seed)
    np.random.seed(seed)

    Config.NUM_AGVS = 3
    Config.GRID_WIDTH = grid_size
    Config.GRID_HEIGHT = grid_size
    Config.TOTAL_TASKS = num_tasks
    Config.SIM_DURATION = 300.0

    env = simpy.Environment()
    scheduler = GreedyScheduler()
    agv_env = AGVEnvironment(env, scheduler=scheduler)
    env.process(agv_env.dispatch())

    # 任务生成
    def task_stream():
        rng = random.Random(seed)
        for i in range(num_tasks):
            yield env.timeout(rng.expovariate(0.5))
            sx, sy = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
            ex, ey = rng.randint(0, grid_size - 1), rng.randint(0, grid_size - 1)
            agv_env.add_task((sx, sy), (ex, ey))

    env.process(task_stream())
    env.run(until=300.0)

    # 收集 AGV 历史
    agv_histories = [agv.history[:] for agv in agv_env.agvs]

    df = pd.DataFrame(agv_env.completed_tasks)
    agv_states = agv_env.get_agv_states()

    return df, agv_histories, agv_states, agv_env.completed_tasks


if run_btn:
    df, agv_histories, agv_states, completed_tasks = run_analysis(
        num_tasks, grid_size, seed)

    st.success(f"分析完成！共完成 {len(df)} 个任务")

    # ---- 指标概览 ----
    metrics = MetricsCollector.summary(df)
    cols = st.columns(5)
    cols[0].metric("平均周转", f"{metrics.get('avg_turnaround', 'N/A')} min")
    cols[1].metric("中位数周转", f"{metrics.get('p50_turnaround', 'N/A')} min")
    cols[2].metric("P90 周转", f"{metrics.get('p90_turnaround', 'N/A')} min")
    cols[3].metric("标准差", f"{metrics.get('std_turnaround', 'N/A')} min")
    cols[4].metric("吞吐量", f"{metrics.get('throughput', 'N/A')}")

    # ---- 时间线 ----
    st.subheader("任务完成与累计指标")
    fig_tl = timeline_chart(df, "任务累计完成与平均周转时间")
    st.plotly_chart(fig_tl, use_container_width=True)

    # ---- 电池电量曲线 ----
    st.subheader("AGV 电池电量变化")
    agv_names = [f"AGV_{i}" for i in range(Config.NUM_AGVS)]
    fig_battery = battery_curve(agv_histories, agv_names)
    st.plotly_chart(fig_battery, use_container_width=True)

    # ---- AGV 利用率热力图 ----
    st.subheader("AGV 利用率分析")
    if not df.empty:
        # 将仿真时间分为 10 个 bin
        time_bins = np.linspace(0, df["completion_time"].max(), 11)
        time_labels = [f"{time_bins[i]:.0f}-{time_bins[i+1]:.0f}" for i in range(10)]

        util_matrix = np.zeros((Config.NUM_AGVS, 10))
        for i, agv_hist in enumerate(agv_histories):
            bin_events = {j: 0 for j in range(10)}
            bin_busy = {j: 0 for j in range(10)}
            for h in agv_hist:
                t = h["time"]
                bin_idx = min(int(t / time_bins[-1] * 10), 9)
                bin_events[bin_idx] += 1
                if h.get("event") in ("MOVE", "TASK_START", "LOAD", "UNLOAD", "CHARGE_START"):
                    bin_busy[bin_idx] += 1

            for j in range(10):
                util_matrix[i, j] = bin_busy[j] / max(bin_events[j], 1)

        fig_heat = utilization_heatmap(
            agv_names, time_labels, util_matrix
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    # ---- 按 AGV 统计 ----
    st.subheader("AGV 任务分配统计")
    turnaround_by_agv = MetricsCollector.turnaround_by_agv(df)
    if not turnaround_by_agv.empty:
        st.dataframe(turnaround_by_agv, use_container_width=True)

    # ---- 任务等待时间 vs 执行时间 ----
    st.subheader("任务等待时间 vs 周转时间")
    if not df.empty:
        df_plot = df.copy()
        # 估算执行时间 = 曼哈顿距离 * MOVE_SPEED + LOAD + UNLOAD
        df_plot["exec_estimate"] = df_plot.apply(
            lambda r: (abs(r["start_node"][0] - r["end_node"][0]) +
                       abs(r["start_node"][1] - r["end_node"][1])) * 0.5 + 0.8,
            axis=1
        )
        df_plot["wait_time"] = df_plot["turnaround"] - df_plot["exec_estimate"]
        df_plot["wait_time"] = df_plot["wait_time"].clip(lower=0)

        import plotly.express as px
        fig_scatter = px.scatter(
            df_plot, x="exec_estimate", y="wait_time",
            color="agv",
            size="turnaround",
            hover_data=["task_id", "turnaround"],
            title="执行时间 vs 等待时间",
            labels={"exec_estimate": "估计执行时间 (min)", "wait_time": "等待时间 (min)"},
            height=400,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ---- 最终地图快照 ----
    st.subheader("最终地图状态")
    fig_map = render_agv_map(
        agv_states,
        completed_tasks=completed_tasks,
        grid_width=grid_size,
        grid_height=grid_size,
    )
    st.plotly_chart(fig_map, use_container_width=True)

    # ---- 原始数据 ----
    st.subheader("原始数据")
    st.dataframe(df, use_container_width=True, height=300)
