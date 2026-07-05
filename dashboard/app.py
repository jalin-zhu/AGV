"""AGV 调度仿真与算法验证平台 —— 主入口"""

import streamlit as st

st.set_page_config(
    page_title="AGV 调度仿真平台",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AGV 调度仿真与算法验证平台")

st.markdown("""
### 欢迎使用 AGV 多车调度仿真平台

本平台基于 **SimPy** 离散事件仿真引擎，提供 AGV 多车调度系统的建模、仿真和算法验证功能。

---

#### 功能导航

| 页面 | 功能 |
|------|------|
| **实时仿真** | 选择调度算法，运行仿真，实时观察 AGV 运动和任务执行 |
| **算法对比** | 一键运行多种算法，通过雷达图、箱线图对比性能 |
| **深度分析** | AGV 利用率热力图、电池消耗曲线、任务等待时间分析 |

#### 支持的调度算法

- **随机调度 (Random)**：随机选择空闲 AGV（下界基准）
- **贪心调度 (Greedy)**：选择距离最近的空闲 AGV
- **遗传算法 (GA)**：全局批量优化任务分配
- **蚁群算法 (ACO)**：基于信息素的在线学习调度
- **DQN 强化学习**：基于 Tianshou 的深度 Q 网络（需先训练模型）

#### 快速开始

1. 点击左侧 **实时仿真** 页面，选择算法并启动仿真
2. 前往 **算法对比** 页面，运行多算法基准测试
3. 进入 **深度分析** 页面，查看系统级性能指标
""")

# 检测模型状态
import os
model_path = os.path.join(os.path.dirname(__file__), "..", "models", "dqn_policy.pth")
if os.path.exists(model_path):
    st.success("DQN 模型已训练，可在仿真中使用 RL 调度器")
else:
    st.info("DQN 模型尚未训练。运行 `python algorithms/rl/dqn_train.py` 开始训练")
