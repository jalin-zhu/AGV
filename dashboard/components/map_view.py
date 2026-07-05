"""网格地图可视化组件"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def render_agv_map(agv_states: list[dict], completed_tasks: list[dict] = None,
                   grid_width: int = 12, grid_height: int = 12,
                   task_queue: list = None) -> go.Figure:
    """
    绘制 AGV 网格地图。
    - agv_states: AGV 当前状态列表
    - completed_tasks: 已完成任务（用于显示起终点连线）
    - grid_width/grid_height: 地图尺寸
    - task_queue: 当前待处理任务队首任务
    """
    fig = go.Figure()

    # --- 网格背景 ---
    for x in range(grid_width + 1):
        fig.add_shape(type="line", x0=x - 0.5, x1=x - 0.5, y0=-0.5, y1=grid_height - 0.5,
                      line=dict(color="#e0e0e0", width=1))
    for y in range(grid_height + 1):
        fig.add_shape(type="line", x0=-0.5, x1=grid_width - 0.5, y0=y - 0.5, y1=y - 0.5,
                      line=dict(color="#e0e0e0", width=1))

    # --- 充电桩位置（固定在地图角落） ---
    charging_positions = [(0, grid_height - 1), (grid_width - 1, 0)]
    cx, cy = zip(*charging_positions)
    fig.add_trace(go.Scatter(
        x=cx, y=cy, mode="markers+text",
        marker=dict(size=24, symbol="star-diamond", color="#FFD700", line=dict(color="#B8860B", width=2)),
        text=["充电桩 1", "充电桩 2"],
        textposition="top center",
        name="充电桩",
    ))

    # --- 已完成任务起终点连线 ---
    if completed_tasks:
        seen = set()
        for t in completed_tasks[-30:]:  # 最近30条
            key = (t.get("start_node"), t.get("end_node"))
            if key not in seen:
                seen.add(key)
                sx, sy = t["start_node"]
                ex, ey = t["end_node"]
                fig.add_trace(go.Scatter(
                    x=[sx, ex], y=[sy, ey], mode="lines",
                    line=dict(color="rgba(100,100,100,0.15)", width=1, dash="dot"),
                    showlegend=False, hoverinfo="skip",
                ))

    # --- AGV 位置 ---
    agv_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, agv in enumerate(agv_states):
        color = agv_colors[i % len(agv_colors)]
        status_symbol = {"IDLE": "circle", "BUSY": "triangle-up", "LOW_BATTERY": "x"}.get(
            agv["status"], "circle")

        fig.add_trace(go.Scatter(
            x=[agv["x"]], y=[agv["y"]],
            mode="markers+text",
            marker=dict(
                size=22, symbol=status_symbol, color=color,
                line=dict(color="white", width=2)
            ),
            text=[agv["name"]],
            textposition="middle right",
            name=agv["name"],
            hovertemplate=(
                f"<b>{agv['name']}</b><br>"
                f"位置: ({agv['x']}, {agv['y']})<br>"
                f"电量: {agv['battery']:.1%}<br>"
                f"状态: {agv['status']}<br>"
                f"已完成: {agv.get('tasks_done', 0)} 任务"
                "<extra></extra>"
            ),
        ))

    # --- 当前队首任务 ---
    if task_queue:
        head_task = task_queue[0]
        sx, sy = head_task["start"]
        ex, ey = head_task["end"]
        fig.add_trace(go.Scatter(
            x=[sx, ex], y=[sy, ey], mode="lines+markers",
            line=dict(color="#FF5722", width=2, dash="dash"),
            marker=dict(size=[10, 12], symbol=["circle", "square"], color=["#FF5722", "#D32F2F"]),
            name="待分配任务",
            hovertemplate="任务 #%{customdata}",
            customdata=[head_task["id"], head_task["id"]],
        ))

    # --- 布局 ---
    fig.update_layout(
        title="AGV 网格地图",
        xaxis=dict(title="X", range=[-1, grid_width], dtick=1, showgrid=False),
        yaxis=dict(title="Y", range=[-1, grid_height], dtick=1, showgrid=False),
        width=600, height=600,
        legend=dict(x=1.02, y=1.0),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def render_turnaround_gantt(completed_df: pd.DataFrame) -> go.Figure:
    """任务周转时间甘特图"""
    if completed_df.empty:
        return go.Figure()

    df = completed_df.copy()
    df["agv_idx"] = df["agv"].str.extract(r"(\d+)").astype(int)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    fig = go.Figure()
    for agv_id in sorted(df["agv_idx"].unique()):
        sub = df[df["agv_idx"] == agv_id]
        color = colors[agv_id % len(colors)]
        fig.add_trace(go.Bar(
            x=sub["task_id"],
            y=sub["turnaround"],
            name=f"AGV_{agv_id}",
            marker_color=color,
            hovertemplate="Task %{x}<br>Turnaround: %{y:.1f} min<extra></extra>",
        ))

    fig.update_layout(
        title="任务周转时间分布",
        xaxis_title="任务 ID",
        yaxis_title="周转时间 (min)",
        barmode="stack",
        height=350,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig
