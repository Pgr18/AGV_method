"""Эталонная дискретно-событийная модель склада (чистый Python, без внешних библиотек).

Упрощения относительно модели AnyLogic (числа будут другими — модель демонстрирует
переносимость методики, а не равенство моделей):
  * маршрут — прямоугольная ломаная между зонами; поворот на 90° со скоростью ω на месте,
    на каждом прямом участке трапециевидный (треугольный) профиль скорости по V, a, d;
  * нет конфликтов AGV на путях (нет блокировок и заторов);
  * зарядка упрощена: при остатке < 15 % полезной ёмкости AGV едет в зону зарядки
    и заряжается до полной полезной ёмкости (576 Вт·ч) мощностью 800 Вт; станций без ограничения;
  * отгрузка — пуассоновский поток запросов (1/75 с), коробки не сбрасываются (нет sink1).
"""
import heapq
import math
import random

SCALE = 1.35                                        # масштаб планировки (калибровка загрузки базы)
LOC = {"I": (0, 0), "O": (0, 40), "C": (5, 20), "Z1": (30, 10), "Z2": (45, 30),
       "Z3": (60, 5), "Z4": (75, 35), "Z5": (90, 20)}
ZONES, ZONE_P = ["Z1", "Z2", "Z3", "Z4", "Z5"], [0.35, 0.2, 0.15, 0.1, 0.2]
UNLOAD_S = {"Z1": 5.0, "Z2": 30.0, "Z3": 20.0, "Z4": 30.0, "Z5": 15.0, "O": 10.0}
LOAD_S, AISLE_TURNS = 10.0, 2
BAT_WH, LOW, P_CHARGE = 576.0, 0.15, 800.0


def segment_time(L, V, a, d):
    """Время прямого участка длиной L с разгоном a, торможением d и маршевой скоростью V."""
    if L >= V * V / (2 * a) + V * V / (2 * d):
        return L / V + V / (2 * a) + V / (2 * d)
    v = math.sqrt(2 * L * a * d / (a + d))
    return v / a + v / d


def leg_time(p, q, V, a, d, w):
    if p == q:
        return 0.0
    (x1, y1), (x2, y2) = LOC[p], LOC[q]
    L = SCALE * (abs(x1 - x2) + abs(y1 - y2))
    turns = int(x1 != x2 and y1 != y2) + AISLE_TURNS
    return (turns + 1) * segment_time(L / (turns + 1), V, a, d) + turns * (math.pi / 2) / w


def simulate(n_agv, V, a, d, w, seed, t_warm=3400.0, t_end=18000.0, arr_p=150.0, arr_s=75.0):
    """Одна репликация. Возвращает словарь с записями операций окна и показателями."""
    rng = random.Random(seed)
    p_avg = 60 + 30 * V + 12 * a * V                  # Вт, как в модели AnyLogic
    agv = [{"pos": "C", "soc": rng.uniform(0.5, 1.0) * BAT_WH} for _ in range(n_agv)]
    idle = set(range(n_agv))
    ev, seq, queue = [], 0, []
    ops = []                                          # [flow, arr, done]
    busy = [0.0]

    def push(t, kind, x):
        nonlocal seq
        seq += 1
        heapq.heappush(ev, (t, seq, kind, x))

    def add_busy(t0, t1):
        busy[0] += max(0.0, min(t1, t_end) - max(t0, t_warm))

    def dispatch(t):
        while queue and idle:
            op = queue.pop(0)
            pick, drop = ("I", op[3]) if op[0] == "P" else (op[3], "O")
            k = min(idle, key=lambda i: (leg_time(agv[i]["pos"], pick, V, a, d, w), i))
            idle.discard(k)
            dur = leg_time(agv[k]["pos"], pick, V, a, d, w) + LOAD_S + leg_time(pick, drop, V, a, d, w) + UNLOAD_S[drop]
            add_busy(t, t + dur)
            agv[k]["pos"], agv[k]["soc"] = drop, agv[k]["soc"] - p_avg * dur / 3600
            push(t + dur, "done", (k, op))

    t = arr_p
    while t <= t_end:
        push(t, "arr", ("P", 2))
        t += arr_p
    t = rng.expovariate(1 / arr_s)
    while t <= t_end:
        push(t, "arr", ("S", 1))
        t += rng.expovariate(1 / arr_s)
    while ev:
        t, _, kind, x = heapq.heappop(ev)
        if t > t_end:
            break
        if kind == "arr":
            for _ in range(x[1]):
                op = [x[0], t, None, rng.choices(ZONES, ZONE_P)[0]]
                ops.append(op)
                queue.append(op)
        elif kind == "done":
            k, op = x
            op[2] = t
            if agv[k]["soc"] < LOW * BAT_WH:          # упрощённая зарядка
                tt = leg_time(agv[k]["pos"], "C", V, a, d, w)
                add_busy(t, t + tt)
                charge = (BAT_WH - agv[k]["soc"] + p_avg * tt / 3600) / P_CHARGE * 3600
                agv[k]["pos"], agv[k]["soc"] = "C", BAT_WH
                push(t + tt + charge, "free", k)
            else:
                idle.add(k)
        else:
            idle.add(x)
        dispatch(t)
    out = {"util": busy[0] / (n_agv * (t_end - t_warm)), "t_warm": t_warm, "t_end": t_end}
    for fl in ("P", "S"):
        mine = [o for o in ops if o[0] == fl]
        win = [o for o in mine if t_warm <= o[1] <= t_end]
        wip0 = sum(1 for o in mine if o[1] < t_warm and (o[2] is None or o[2] > t_warm))
        wip1 = sum(1 for o in mine if o[2] is None)
        out[fl] = {"arr": [o[1] for o in win], "done": [o[2] for o in win], "offered": len(win),
                   "backlog": (wip1 - wip0) / max(len(win), 1)}
    placed = sum(1 for o in ops if o[0] == "P" and o[2] is not None and o[2] >= t_warm)
    out["energy"] = p_avg * busy[0] / 3600 / max(placed, 1)
    return out
