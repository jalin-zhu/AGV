"""SimPy AGV 仿真环境 —— AGV 实体、充电桩、核心调度循环"""

import simpy
from agv_sim.config import Config


class AGV:
    """单台 AGV 实体"""

    def __init__(self, env: simpy.Environment, agv_id: int, environment: "AGVEnvironment"):
        self.env = env
        self.id = agv_id
        self.name = f"AGV_{agv_id}"
        self._env_ref = environment           # 对上层环境的引用

        self.x: int = 0
        self.y: int = 0
        self.battery: float = Config.BATTERY_CAPACITY
        self.is_idle: bool = True
        self.total_travel: float = 0.0
        self.total_energy: float = 0.0
        self.tasks_completed: int = 0

        # 时序日志（供可视化用）
        self.history: list[dict] = []

    @property
    def position(self) -> tuple[int, int]:
        return (self.x, self.y)

    @property
    def status(self) -> str:
        if self.battery < Config.ENERGY_PER_UNIT * 3:
            return "LOW_BATTERY"
        if not self.is_idle:
            return "BUSY"
        return "IDLE"

    def _log(self, event: str, **kwargs):
        self.history.append({
            "time": round(self.env.now, 2),
            "agv": self.name,
            "event": event,
            "x": self.x,
            "y": self.y,
            "battery": round(self.battery, 3),
            **kwargs,
        })

    def move_to(self, tx: int, ty: int):
        """移动至目标节点，消耗时间与电量"""
        dist = abs(self.x - tx) + abs(self.y - ty)
        travel_time = dist * Config.MOVE_SPEED
        energy_need = dist * Config.ENERGY_PER_UNIT

        if self.battery < energy_need:
            yield self.env.process(self.charge())

        yield self.env.timeout(travel_time)
        self.x, self.y = tx, ty
        self.battery -= energy_need
        self.total_travel += dist
        self.total_energy += energy_need
        self._log("MOVE", dist=dist, travel_time=round(travel_time, 2))

    def charge(self):
        """去充电桩充电（竞争充电桩资源）"""
        self._log("CHARGE_START")
        with self._env_ref.charging_station.request() as req:
            yield req
            need = Config.BATTERY_CAPACITY - self.battery
            charge_time = need / Config.CHARGE_RATE
            yield self.env.timeout(charge_time)
            self.battery = Config.BATTERY_CAPACITY
        self._log("CHARGE_END")

    def execute_task(self, task: dict):
        """执行一次完整搬运：空驶→装载→重载→卸载"""
        self.is_idle = False
        start_t = self.env.now
        self._log("TASK_START", task_id=task["id"])

        # 1. 空驶到起点
        yield self.env.process(self.move_to(task["start"][0], task["start"][1]))
        # 2. 装载
        yield self.env.timeout(Config.LOAD_TIME)
        self._log("LOAD", task_id=task["id"])
        # 3. 重载到终点
        yield self.env.process(self.move_to(task["end"][0], task["end"][1]))
        # 4. 卸载
        yield self.env.timeout(Config.UNLOAD_TIME)
        self._log("UNLOAD", task_id=task["id"])

        self.is_idle = True
        self.tasks_completed += 1
        turnaround = self.env.now - task["release_time"]
        self._log("TASK_DONE", task_id=task["id"], turnaround=round(turnaround, 2))

        self._env_ref.completed_tasks.append({
            "task_id": task["id"],
            "agv": self.name,
            "start_node": task["start"],
            "end_node": task["end"],
            "weight": task.get("weight", 1.0),
            "release_time": task["release_time"],
            "completion_time": self.env.now,
            "turnaround": round(turnaround, 2),
        })


class AGVEnvironment:
    """AGV 系统仿真环境"""

    def __init__(self, env: simpy.Environment, scheduler=None):
        self.env = env
        self.scheduler = scheduler                # 外部注入的调度器
        self.agvs = [AGV(env, i, self) for i in range(Config.NUM_AGVS)]
        self.task_queue: list[dict] = []
        self.completed_tasks: list[dict] = []
        self.charging_station = simpy.Resource(env, capacity=Config.NUM_CHARGING_STATIONS)
        self._task_counter = 0

    def add_task(self, start_node: tuple[int, int], end_node: tuple[int, int],
                 weight: float = 1.0):
        """向任务池添加新任务"""
        self._task_counter += 1
        self.task_queue.append({
            "id": self._task_counter,
            "start": start_node,
            "end": end_node,
            "weight": weight,
            "release_time": self.env.now,
        })

    def dispatch(self):
        """核心调度循环 —— 检查任务队列并分配 AGV"""
        while True:
            if self.task_queue:
                idle_agvs = [a for a in self.agvs if a.is_idle]
                if idle_agvs and self.scheduler:
                    task = self.task_queue.pop(0)
                    chosen = self.scheduler.select_agv(task, idle_agvs)
                    self.env.process(chosen.execute_task(task))
            yield self.env.timeout(Config.DISPATCH_INTERVAL)

    def get_idle_agvs(self) -> list[AGV]:
        return [a for a in self.agvs if a.is_idle]

    def get_agv_states(self) -> list[dict]:
        """返回所有 AGV 当前状态的快照"""
        return [{
            "name": a.name,
            "x": a.x, "y": a.y,
            "battery": a.battery,
            "is_idle": a.is_idle,
            "status": a.status,
            "tasks_done": a.tasks_completed,
            "total_travel": a.total_travel,
        } for a in self.agvs]
