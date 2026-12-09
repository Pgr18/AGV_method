"""Этап 2. Показатели уровня обслуживания и нормативы по базовому сценарию.

Доля опозданий считается по когорте поступлений [t0; t_end - T]: незавершённая
операция когорты ждёт не меньше T и потому считается опоздавшей (без смещения выживших).
"""
import math
from dataclasses import dataclass

from .stats import mean_ci, round_half_up


def late_counts(flow, t0, t_end, norm):
    """(опоздавшие, размер когорты) при нормативе norm, с; None — данных нет.

    Уровень R: пересчёт по записям; уровень A: значения среды, если она считала при том же нормативе."""
    if flow.arr is not None:
        k = n = 0
        for a, d in zip(flow.arr, flow.done):
            if t0 <= a <= t_end - norm:
                n += 1
                k += d is None or d - a > norm
        return k, n
    if flow.late_n is not None and flow.late_norm_s is not None and abs(flow.late_norm_s - norm) < 1e-9:
        return flow.late_n, flow.cohort_n
    return None


def late_share(rep, flow, norm):
    c = late_counts(rep.flows[flow], rep.t_warmup_s, rep.t_end_s, norm)
    return None if c is None or c[1] == 0 else c[0] / c[1]


def p95(rep, flow, cfg):
    """(оценка p95, признак цензурирования): ранговая оценка ⌈q·n⌉ по когорте [t0; t_end - cut],
    незавершённые = +∞; если ранговый элемент бесконечен — нижняя граница: элемент того же ранга
    при замене незавершённых их возрастом t_end - a (время незавершённой операции не меньше возраста)."""
    f = rep.flows[flow]
    if f.arr is None:
        return f.p95_s, f.p95_censored
    t0, te = rep.t_warmup_s, rep.t_end_s
    coh = [(a, d) for a, d in zip(f.arr, f.done) if t0 <= a <= te - cfg.p95_cut_s]
    if not coh:
        return None, False
    k = max(0, min(len(coh) - 1, math.ceil(cfg.quantile * len(coh) - 1e-9) - 1))
    v = sorted(math.inf if d is None else d - a for a, d in coh)[k]
    if math.isinf(v):
        return sorted(te - a if d is None else d - a for a, d in coh)[k], True
    return v, False


@dataclass
class Norm:
    flow: str
    p95_per_rep: list
    mean: float
    hw: float
    upper: float
    value: float          # принятый норматив T95, с
    censored: int         # число репликаций с цензурированной оценкой p95


def norms_from_base(reps, cfg, flows=("P", "S")):
    """Норматив T95 потока = верхняя граница ДИ среднего p95 по репликациям базы, округлённая до шага."""
    if len(reps) < 2:
        raise ValueError(f"норматив этапа 2 требует ≥ 2 репликаций базы уровня R или A (получено {len(reps)})")
    out = {}
    for fl in flows:
        vals = [p95(r, fl, cfg) for r in reps]
        xs = [v for v, _ in vals]
        if None in xs:
            raise ValueError(f"p95 потока {fl} не определён в репликациях базы {[i for i, x in enumerate(xs) if x is None]}"
                             " (пустая когорта или нет данных)")
        m, hw, up = mean_ci(xs, cfg.alpha, cfg.ci_two_sided_norm)
        out[fl] = Norm(fl, xs, m, hw, up, round_half_up(up, cfg.norm_round_s), sum(c for _, c in vals))
    return out


def energy_ref(reps):
    """e0 — средний удельный расход энергии базового сценария, Вт·ч/ед."""
    xs = [r.energy_wh_per_unit for r in reps if r.energy_wh_per_unit is not None]
    return sum(xs) / len(xs) if xs else None
