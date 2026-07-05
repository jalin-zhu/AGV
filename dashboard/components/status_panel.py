"""AGV 实时状态面板组件"""

import streamlit as st


def render_status_panel(agv_states: list[dict], sim_time: float = 0.0,
                        queue_len: int = 0, completed: int = 0):
    """渲染 AGV 实时状态卡片"""

    st.markdown(f"**仿真时间:** {sim_time:.1f} min &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"**队列:** {queue_len} &nbsp;&nbsp;|&nbsp;&nbsp; **已完成:** {completed}")

    cols = st.columns(len(agv_states))
    status_emoji = {"IDLE": "green", "BUSY": "orange", "LOW_BATTERY": "red"}

    for i, agv in enumerate(agv_states):
        with cols[i]:
            color = status_emoji.get(agv["status"], "gray")
            st.markdown(f"""
            <div style="border:1px solid #{'4CAF50' if color == 'green' else 'FF9800' if color == 'orange' else 'F44336'};
                        border-radius:10px; padding:12px; text-align:center;">
                <h4 style="margin:0">{agv['name']}</h4>
                <p style="font-size:2em; margin:5px 0">{'🟢' if color == 'green' else '🟠' if color == 'orange' else '🔴'}</p>
                <p>位置: ({agv['x']}, {agv['y']})</p>
                <p>电量: {agv['battery']:.0%}</p>
                <p>状态: {agv['status']}</p>
                <p>已完成: {agv.get('tasks_done', 0)}</p>
            </div>
            """, unsafe_allow_html=True)


def render_metrics_bar(metrics: dict):
    """渲染顶部指标栏"""
    if not metrics:
        return

    cols = st.columns(len(metrics))
    for i, (label, value) in enumerate(metrics.items()):
        with cols[i]:
            st.metric(label=label, value=value)
