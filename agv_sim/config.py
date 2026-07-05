"""全局仿真参数配置"""


class Config:
    # --- 地图 ---
    GRID_WIDTH: int = 12
    GRID_HEIGHT: int = 12

    # --- AGV ---
    NUM_AGVS: int = 3
    BATTERY_CAPACITY: float = 1.0          # 满电 1.0
    MOVE_SPEED: float = 0.5                # 每单位曼哈顿距离耗时 (min)
    ENERGY_PER_UNIT: float = 0.06           # 每单位距离耗电比例
    LOAD_TIME: float = 0.5                  # 装载耗时 (min)
    UNLOAD_TIME: float = 0.3                # 卸载耗时 (min)

    # --- 充电桩 ---
    NUM_CHARGING_STATIONS: int = 2
    CHARGE_RATE: float = 0.2               # 每 min 充电比例 (充满=5min)

    # --- 任务 ---
    TASK_ARRIVAL_RATE: float = 0.5          # 泊松到达率 λ (avg 1/λ = 2min间隔)
    TOTAL_TASKS: int = 50

    # --- 仿真 ---
    SIM_DURATION: float = 200.0             # 仿真总时长 (min)
    DISPATCH_INTERVAL: float = 0.1          # 调度轮询间隔 (min)
    RANDOM_SEED: int = 42

    @classmethod
    def to_dict(cls) -> dict:
        return {k: v for k, v in vars(cls).items()
                if not k.startswith("_") and not callable(v)}
