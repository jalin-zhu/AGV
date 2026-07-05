"""性能指标采集与统计"""

import numpy as np
import pandas as pd


class MetricsCollector:
    """从 completed_tasks 与 AGV 历史中提取关键指标"""

    @staticmethod
    def from_completed(completed: list[dict]) -> pd.DataFrame:
        if not completed:
            return pd.DataFrame()
        return pd.DataFrame(completed)

    @staticmethod
    def summary(df: pd.DataFrame) -> dict:
        """返回核心 KPI 汇总字典"""
        if df.empty:
            return {}
        return {
            "total_tasks": len(df),
            "avg_turnaround": round(df["turnaround"].mean(), 2),
            "max_turnaround": round(df["turnaround"].max(), 2),
            "min_turnaround": round(df["turnaround"].min(), 2),
            "std_turnaround": round(df["turnaround"].std(), 2),
            "p50_turnaround": round(df["turnaround"].quantile(0.5), 2),
            "p90_turnaround": round(df["turnaround"].quantile(0.9), 2),
            "p95_turnaround": round(df["turnaround"].quantile(0.95), 2),
            "throughput": round(len(df) / (df["completion_time"].max() - df["release_time"].min()), 3)
                           if len(df) > 1 else 0,
        }

    @staticmethod
    def agv_utilization(agv_states: list[dict]) -> dict[str, float]:
        """按 AGV 统计利用率（空闲/忙/充电时间占比）"""
        if not agv_states:
            return {}
        result = {}
        for agv in agv_states:
            result[agv["name"]] = {
                "tasks_done": agv["tasks_done"],
                "total_travel": agv["total_travel"],
            }
        return result

    @staticmethod
    def turnaround_by_agv(df: pd.DataFrame) -> pd.DataFrame:
        """按 AGV 分组统计周转时间"""
        if df.empty or "agv" not in df.columns:
            return pd.DataFrame()
        return df.groupby("agv")["turnaround"].agg(["mean", "std", "count"]).reset_index()

    @staticmethod
    def energy_stats(agv_history: list[dict]) -> dict:
        """统计电池消耗（从 AGV 历史日志中汇总）"""
        if not agv_history:
            return {}
        moves = [h for h in agv_history if h.get("event") == "MOVE"]
        total_energy = sum(h.get("dist", 0) for h in moves)
        return {
            "total_moves": len(moves),
            "total_energy_consumed": round(total_energy * 0.06, 2),  # ENERGY_PER_UNIT
            "avg_travel_per_move": round(np.mean([h.get("dist", 0) for h in moves]), 2) if moves else 0,
        }
