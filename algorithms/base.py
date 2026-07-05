"""调度器抽象接口"""

from abc import ABC, abstractmethod


class BaseScheduler(ABC):
    """所有调度算法必须实现此接口"""

    def __init__(self, name: str = "Base"):
        self.name = name

    @abstractmethod
    def select_agv(self, task: dict, idle_agvs: list) -> "AGV":
        """
        从空闲 AGV 列表中选择一台执行 task。
        - task:      {"id", "start": (x,y), "end": (x,y), "weight", "release_time"}
        - idle_agvs: AGV 对象列表
        返回: 选中的 AGV 对象
        """
        ...
