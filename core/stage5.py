"""Этап 5. Проверка корректности запуска оптимизатора и правило кандидатов.

Оптимизатор подключаемый (интерфейс Optimizer); его результат — кандидат, а не решение:
кандидат проверяется независимым прогоном этапа 6; при отказе — следующий кандидат
с тем же N, при их отсутствии — N + 1 с оптимизацией при фиксированном N.
"""
from dataclasses import dataclass
from typing import Protocol

from .stage6 import rep_feasible, all3


class Optimizer(Protocol):
    def optimize(self, norms, cfg, e0, n_range=None, n_fixed=None):
        """Запуски OptimizationRun (в хронологическом порядке) для диапазона N или фиксированного N."""


def objective(rep, e0, cfg):
    """J = N_AGV + w·e/e0; если среда уже вычислила J — берётся её значение."""
    if rep.objective is not None:
        return rep.objective
    return rep.point.n_agv + cfg.energy_weight * rep.energy_wh_per_unit / e0


def norms_in_effect(applied, norms2, cfg):
    """Нормативы, при которых принимаются решения по прогону: применённые в среде, если они
    совпадают с нормативами этапа 2 в пределах допуска norm_match_tol_s, иначе нормативы этапа 2."""
    out = {}
    for fl, T in norms2.items():
        a = applied.get(f"norm_{fl}_s")
        out[fl] = a if a and abs(a - T) <= cfg.norm_match_tol_s else T
    return out


def check_applied(reps, norms, cfg):
    """Нормативы и допуски, применённые в среде, совпадают с нормативами этапа 2.
    Для данных уровня R (сырые записи) доли опозданий считает ядро — проверка не нужна."""
    issues = []
    reps = [r for r in reps if any(f.arr is None for f in r.flows.values())]
    for fl, T in norms.items():
        if not reps:
            break
        vals = {r.applied.get(f"norm_{fl}_s") for r in reps}
        if any(v is None or v <= 0 for v in vals):
            issues.append(f"норматив {fl} в прогонах не задан ({sorted(map(str, vals))})")
        elif any(abs(v - T) > cfg.norm_match_tol_s for v in vals):
            issues.append(f"норматив {fl} в прогонах {sorted(vals)} ≠ {T:g} с (этап 2)")
    deltas = {r.applied.get("delta") for r in reps} - {None}
    if any(abs(d - cfg.backlog_max) > 1e-9 for d in deltas):
        issues.append(f"допуск баланса в среде {sorted(deltas)} ≠ δ={cfg.backlog_max:g}")
    return issues


def reps_differ(groups):
    """Репликации одной точки различаются: True / False / None (нет точек с ≥ 2 репликациями)."""
    multi = [g for g in groups if len(g) >= 2]
    if not multi:
        return None
    return all(len({r.fingerprint() for r in g}) == len(g) for g in multi)


def validate_run(run, norms, cfg):
    """Условия этапа 5 перед использованием результатов: (корректен?, замечания)."""
    reps = [r for e in run.evaluations for r in e.reps]
    issues = check_applied(reps, norms, cfg)
    warn = []
    lm = {r.applied.get("late_max") for r in reps} - {None}
    if lm and lm != {cfg.late_max_opt}:
        warn.append(f"допуск опозданий в оптимизации {sorted(lm)} ≠ {cfg.late_max_opt:g}")
    d = reps_differ([e.reps for e in run.evaluations])
    if d is False:
        issues.append("репликации одной точки совпадают (фиксированное начальное значение генератора)")
    elif d is None:
        warn.append("различие репликаций не проверяемо: на оценку точки в данных по одной репликации")
    return not issues, issues, warn


def validate_check(exp, norms, cfg):
    """Условия проверочного прогона этапа 6: нормативы, независимость и число репликаций."""
    reps = exp.replications
    issues = check_applied(reps, norms, cfg) if reps else []
    if exp.summary is not None and not reps:
        for fl, T in norms.items():
            a = exp.summary.applied.get(f"norm_{fl}_s")
            if a is None or abs(a - T) > cfg.norm_match_tol_s:
                issues.append(f"сводка рассчитана при нормативе {fl}={a}")
    n = len(reps) if reps else (exp.summary.n_reps if exp.summary else 0)
    if n < cfg.n_reps_check:
        issues.append(f"репликаций {n} < {cfg.n_reps_check}")
    if exp.seed_policy == "crn":
        issues.append("проверка на общих случайных числах оптимизатора (нужны независимые)")
    if reps and reps_differ([reps]) is False:
        issues.append("репликации совпадают")
    return issues


@dataclass
class Candidate:
    point: object
    J: float
    n_reps: int
    feasible: object               # требование в каждой репликации (True/False/None)
    source: str


def point_table(run, norms, e0, cfg):
    """Сводка оценённых точек запуска: J (среднее по репликациям) и выполнение требований
    в каждой репликации при допуске late_max_opt."""
    by = {}
    for e in run.evaluations:
        by.setdefault(e.point, []).extend(e.reps)
    out = []
    for p, reps in by.items():
        feas = all3(rep_feasible(r, norms_in_effect(r.applied, norms, cfg), cfg, cfg.late_max_opt) for r in reps)
        J = sum(objective(r, e0, cfg) for r in reps) / len(reps)
        out.append(Candidate(p, J, len(reps), feas, run.run_id))
    return out


def candidates(run, norms, e0, cfg, n_agv=None):
    """Правило 5.2: кандидаты по возрастанию J среди допустимых точек; первым — итог оптимизатора."""
    tab = [c for c in point_table(run, norms, e0, cfg) if c.feasible is True]
    tab.sort(key=lambda c: c.J)
    out = []
    if run.declared_best is not None:
        twin = next((c for c in tab if run.declared_best.max_rel_dev(c.point) < 1e-3), None)
        if twin:
            tab.remove(twin)
        out.append(Candidate(run.declared_best, run.declared_objective if run.declared_objective is not None
                             else (twin.J if twin else float("nan")), twin.n_reps if twin else 0, True,
                             run.run_id + " (итог оптимизатора)"))
    out += tab
    return [c for c in out if n_agv is None or c.point.n_agv == n_agv]
