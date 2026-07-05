"""通用图表组件"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def radar_chart(metrics_dict: dict[str, dict], title: str = "算法性能雷达图") -> go.Figure:
    """
    雷达图：对比多种算法的多项指标。
    metrics_dict = {algo_name: {"metric1": val, "metric2": val, ...}, ...}
    """
    if not metrics_dict:
        return go.Figure()

    first = next(iter(metrics_dict.values()))
    categories = list(first.keys())

    fig = go.Figure()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, (algo, vals) in enumerate(metrics_dict.items()):
        fig.add_trace(go.Scatterpolar(
            r=[vals.get(c, 0) for c in categories],
            theta=categories,
            fill="toself",
            name=algo,
            line_color=colors[idx % len(colors)],
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1.0])),
        title=title,
        height=450,
        margin=dict(l=40, r=40, t=50, b=30),
    )
    return fig


def box_comparison(data_dict: dict[str, list[float]], title: str = "周转时间分布对比") -> go.Figure:
    """
    箱线图：对比多种算法的周转时间分布。
    data_dict = {algo_name: [turnaround1, turnaround2, ...], ...}
    """
    fig = go.Figure()

    for algo, values in data_dict.items():
        fig.add_trace(go.Box(
            y=values, name=algo,
            boxmean="sd",
            marker_color=None,
        ))

    fig.update_layout(
        title=title,
        yaxis_title="周转时间 (min)",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def timeline_chart(df: pd.DataFrame, title: str = "任务完成时间线") -> go.Figure:
    """任务完成随时间变化的折线图"""
    if df.empty:
        return go.Figure()

    df = df.sort_values("completion_time").copy()
    df["cum_count"] = range(1, len(df) + 1)
    df["cum_turnaround"] = df["turnaround"].expanding().mean()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(x=df["completion_time"], y=df["cum_count"],
                   mode="lines+markers", name="累计完成数",
                   line=dict(color="#1f77b4")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df["completion_time"], y=df["cum_turnaround"],
                   mode="lines", name="平均周转时间",
                   line=dict(color="#ff7f0e", dash="dash")),
        secondary_y=True,
    )

    fig.update_xaxes(title_text="仿真时间 (min)")
    fig.update_yaxes(title_text="累计完成数", secondary_y=False)
    fig.update_yaxes(title_text="平均周转 (min)", secondary_y=True)
    fig.update_layout(title=title, height=350, margin=dict(l=20, r=20, t=40, b=20),
                      hovermode="x unified")
    return fig


def utilization_heatmap(agv_names: list[str], time_bins: list[str],
                        utilization_matrix: np.ndarray) -> go.Figure:
    """AGV 利用率热力图"""
    if utilization_matrix.size == 0:
        return go.Figure()

    fig = go.Figure(data=go.Heatmap(
        z=utilization_matrix,
        x=time_bins,
        y=agv_names,
        colorscale="YlOrRd",
        colorbar=dict(title="利用率"),
    ))

    fig.update_layout(
        title="AGV 利用率热力图",
        xaxis_title="时间段",
        yaxis_title="AGV",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def battery_curve(agv_histories: list[list[dict]], agv_names: list[str]) -> go.Figure:
    """电池电量变化曲线"""
    fig = go.Figure()

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, history in enumerate(agv_histories):
        if not history:
            continue
        times = [h["time"] for h in history if "battery" in h]
        batteries = [h["battery"] for h in history if "battery" in h]
        if times:
            fig.add_trace(go.Scatter(
                x=times, y=batteries,
                mode="lines",
                name=agv_names[i] if i < len(agv_names) else f"AGV_{i}",
                line=dict(color=colors[i % len(colors)], width=2),
            ))

    fig.add_hline(y=0.2, line_dash="dash", line_color="red", annotation_text="低电阈值")
    fig.update_layout(
        title="电池电量变化",
        xaxis_title="仿真时间 (min)",
        yaxis_title="电量",
        yaxis=dict(range=[0, 1.05]),
        height=350,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="x unified",
    )
    return fig
