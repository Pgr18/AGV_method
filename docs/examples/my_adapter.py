"""Пример подключения своей среды моделирования: адаптер + план + запуск методики.

Функция toy_simulator — заглушка «внешней среды»: замените её вызовом своей модели
(API среды, запуск исполняемого файла, чтение выгрузки) и верните то же самое —
моменты поступления и завершения операций окна наблюдения.

Запуск из каталога, содержащего пакет agvmethod:
    python agvmethod/docs/examples/my_adapter.py
"""
import heapq
import math
import random

from agvmethod.adapters.base import Capabilities, SimulatorAdapter
from agvmethod.config import MethodConfig
from agvmethod.contract import ExperimentResult, FlowResult, Point, ReplicationResult
from agvmethod.core import stage8
from agvmethod.optimizers import RandomSearchOptimizer
from agvmethod.pipeline import Plan, run_methodology

T_WARM, T_END = 1800.0, 12600.0


def toy_simulator(n_agv, speed, accel, decel, turn_rate, seed):
    """Игрушечная модель: N AGV обслуживают два пуассоновских потока операций в порядке поступления.
    Возвращает {"ops": [(поток, поступление, завершение | None)], "util": доля, "energy": Вт·ч/ед.}."""
    rng = random.Random(seed)
    arrivals = []
    for flow, mean_gap in (("P", 70.0), ("S", 90.0)):
        t = rng.expovariate(1 / mean_gap)
        while t < T_END:
            arrivals.append((t, flow))
            t += rng.expovariate(1 / mean_gap)
    arrivals.sort()
    free = [0.0] * n_agv                     # момент освобождения каждого AGV
    heapq.heapify(free)
    ops, busy = [], 0.0
    for a, flow in arrivals:
        dist = rng.uniform(40, 120)          # длина маршрута, м
        move = dist / speed + speed / (2 * accel) + speed / (2 * decel)
        dur = move + 4 * (math.pi / 2) / turn_rate + 30.0   # 4 поворота + погрузка/выгрузка
        start = max(a, heapq.heappop(free))
        end = start + dur
        heapq.heappush(free, end)
        busy += max(0.0, min(end, T_END) - max(start, T_WARM))
        ops.append((flow, a, end if end <= T_END else None))
    power = 60 + 30 * speed + 12 * accel * speed            # Вт
    placed = sum(1 for f, a, d in ops if f == "P" and d is not None and a >= T_WARM)
    return {"ops": ops, "util": busy / (n_agv * (T_END - T_WARM)),
            "energy": power * busy / 3600 / max(placed, 1)}


class MySimulatorAdapter:
    """Адаптер: единственная часть, знающая среду моделирования."""
    capabilities = Capabilities("Моя среда (пример)", offline=False, data_levels="R",
                                note="игрушечная модель из docs/examples/my_adapter.py")

    def __init__(self, master_seed=1):
        self._rng = random.Random(master_seed)

    def run(self, point, n_reps, seed_policy, series=None):
        # crn — общие случайные числа (оптимизация, этап 5); independent — независимые (этапы 2, 6)
        seeds = ([1000 + i for i in range(n_reps)] if seed_policy == "crn"
                 else [self._rng.randrange(1, 2 ** 31) for _ in range(n_reps)])
        reps = []
        for i, s in enumerate(seeds):
            out = toy_simulator(point.n_agv, point.get("speed"), point.get("accel"), point.get("decel"),
                                point.get("turn_rate"), s)
            flows = {}
            for fl in ("P", "S"):
                win = [(a, d) for f, a, d in out["ops"] if f == fl and a >= T_WARM]
                pending_end = sum(1 for f, a, d in out["ops"] if f == fl and d is None)
                pending_start = sum(1 for f, a, d in out["ops"]
                                    if f == fl and a < T_WARM and (d is None or d > T_WARM))
                flows[fl] = FlowResult(arr=[a for a, _ in win], done=[d for _, d in win],
                                       backlog=(pending_end - pending_start) / max(len(win), 1),
                                       offered=len(win))
            reps.append(ReplicationResult(point, i, s, seed_policy, T_WARM, T_END, flows,
                                          util=out["util"], energy_wh_per_unit=out["energy"]))
        return ExperimentResult(point, point, series or "", seed_policy, reps, source=f"my-sim seeds {seeds[0]}…")


RANGES = {"speed": (1.0, 2.0), "accel": (0.5, 3.0), "decel": (0.5, 3.0), "turn_rate": (0.6, 3.0)}

MY_PLAN = Plan(
    base_point=Point.make(6, speed=1.0, accel=0.5, decel=0.5, turn_rate=0.6),   # базовый сценарий (этап 2)
    ranges=RANGES,                                                              # диапазоны этапа 4
    n_range=(2, 6),                                                             # диапазон N (≤ N базы)
    scans={"speed": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]},   # сетка перебора 6.4
    expert={"1": "пример: два пуассоновских потока (70 и 90 с)", "3": "игрушечная модель my_adapter.py",
            "4": "диапазоны как в демонстрационном плане", "7": "не выполнялась"})


if __name__ == "__main__":
    adapter = MySimulatorAdapter(master_seed=1)
    assert isinstance(adapter, SimulatorAdapter)          # проверка интерфейса (Protocol)
    optimizer = RandomSearchOptimizer(adapter, RANGES, n_points=15, n_reps=5)
    res = run_methodology(adapter, optimizer, MY_PLAN, MethodConfig())
    print("нормативы этапа 2:", res.norms2)
    print("решение:", res.solution.point.label() if res.solution else "не найдено")
    print(stage8.to_markdown(res.requirements))
