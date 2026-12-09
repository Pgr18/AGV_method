"""Этап 6. Приёмка по агрегату, устойчивость (чувствительность), граница по перебору.

Требование к времени проверяется по агрегату репликаций: верхняя граница ДИ средней доли
опозданий ≤ 5 % для каждого потока; баланс потоков — в каждой репликации (backlog ≤ δ).
Вердикты трёхзначные: True (выполнено), False (не выполнено), None (данных недостаточно).
"""
import math
from dataclasses import dataclass, field

from .stage2 import late_share, p95
from .stats import mean_ci, t_quantile, upper_bound_from_mean


def all3(xs):
    """Трёхзначное «И»: False, если есть False; None, если есть None; иначе True."""
    xs = list(xs)
    return False if False in xs else (None if None in xs else True)


@dataclass
class Verdict:
    accepted: object               # True / False / None
    level: str                     # уровень данных, по которому принято решение
    flows: dict = field(default_factory=dict)   # поток -> (среднее, верхняя граница, ok)
    backlog_ok: object = None
    reasons: list = field(default_factory=list)

    @property
    def word(self):
        return {True: "ДОПУСТИМО", False: "НЕДОПУСТИМО", None: "НЕ ОПРЕДЕЛЕНО"}[self.accepted]

    def brief(self):
        f = "; ".join(f"late{k} {m:.4f} (верх. {u:.4f})" for k, (m, u, _) in self.flows.items())
        b = {True: "backlog ok", False: "backlog > δ", None: "backlog ?"}[self.backlog_ok]
        return f"{f}; {b}; уровень {self.level}"


def accept(exp, norms, cfg, limit=None):
    """Правило 6.1: приёмка точки по агрегату репликаций при нормативах norms = {поток: T, с}."""
    L = cfg.late_max_accept if limit is None else limit
    v = Verdict(None, exp.level)
    if exp.replications:
        reps = exp.replications
        for fl, T in norms.items():
            xs = [late_share(r, fl, T) for r in reps]
            if None in xs:
                v.flows[fl] = (math.nan, math.nan, None)
                v.reasons.append(f"доли опозданий {fl} не рассчитаны при T={T:g} с")
                continue
            m, _, up = mean_ci(xs, cfg.alpha, cfg.ci_two_sided_accept)
            v.flows[fl] = (m, up, up <= L)
        bl = [r.flows[fl].backlog for r in reps for fl in norms]
        v.backlog_ok = None if None in bl else max(bl) <= cfg.backlog_max
    elif exp.summary is not None:
        s = exp.summary
        for fl, T in norms.items():
            st = s.stats.get(f"late_{fl}")
            a = s.applied.get(f"norm_{fl}_s")
            if st is None or a is None or abs(a - T) > 1e-9:   # норматив сводки неизвестен — решения нет
                v.flows[fl] = (math.nan, math.nan, None)
                v.reasons.append(f"сводка {fl} рассчитана не при T={T:g} с")
                continue
            if s.level == "P":   # hw среды — полуширина двустороннего ДИ; при одностороннем — пересчёт
                k = 1.0 if cfg.ci_two_sided_accept else t_quantile(s.n_reps, cfg.alpha, False) / t_quantile(
                    s.n_reps, cfg.alpha, True)
                up = st.mean + k * st.hw
            else:  # S: только среднее; граница значений — допуск среды, если все репликации его выполнили
                cap = s.late_max_applied if s.frac_ok == 1.0 and s.late_max_applied else 1.0
                up = min(upper_bound_from_mean(st.mean, s.n_reps, cap, cfg.alpha, cfg.ci_two_sided_accept), cap)
                v.reasons.append(f"{fl}: верхняя граница оценена сверху по среднему (значения ≤ {cap:g})")
            ok = up <= L if s.level == "P" or st.mean > L or up <= L else None
            v.flows[fl] = (st.mean, up, ok)
        mb = s.max_backlog
        v.backlog_ok = None if not mb else max(mb.values()) <= cfg.backlog_max
    v.accepted = all3([ok for _, _, ok in v.flows.values()] + [v.backlog_ok])
    return v


def rep_feasible(rep, norms, cfg, late_max):
    """Требование в одной репликации (этап 5): backlog ≤ δ и доля опозданий ≤ late_max по каждому потоку."""
    res = []
    for fl, T in norms.items():
        x, b = late_share(rep, fl, T), rep.flows[fl].backlog
        res += [None if x is None else x <= late_max, None if b is None else b <= cfg.backlog_max]
    return all3(res)


def point_p95(exp, cfg, flows=("P", "S")):
    """Среднее по репликациям p95 каждого потока (или из сводки)."""
    out = {}
    for fl in flows:
        if exp.replications:
            xs = [p95(r, fl, cfg)[0] for r in exp.replications]
            out[fl] = sum(xs) / len(xs) if None not in xs else None
        elif exp.summary and f"p95_{fl}" in exp.summary.stats:
            out[fl] = exp.summary.stats[f"p95_{fl}"].mean
        else:
            out[fl] = None
    return out


@dataclass
class SensChar:
    char: str
    rows: dict                      # шаг -> (Verdict, {поток: p95})
    tol: tuple                      # (нижний, верхний) шаг, в пределах которого требования выполнены
    robust: object                  # выполнены ли требования при ±robust_step
    effect: float                   # наибольшее относительное изменение p95


def tolerance(step_ok):
    """Допуск: наибольший непрерывный интервал шагов вокруг 0, где приёмка выполнена (True)."""
    lo = hi = 0.0
    for s in sorted((s for s in step_ok if s < 0), reverse=True):
        if step_ok[s] is not True:
            break
        lo = s
    for s in sorted(s for s in step_ok if s > 0):
        if step_ok[s] is not True:
            break
        hi = s
    return lo, hi


def analyze_char(char, base_p95, rows, cfg):
    """Правило 6.3: допуск характеристики, устойчивость при ±10 %, влияние на KPI.
    Шаг cfg.sens_steps без данных считается неопределённым (None) и прерывает непрерывный интервал."""
    ok = {s: None for s in cfg.sens_steps}
    ok.update({s: v.accepted for s, (v, _) in rows.items()})
    lo, hi = tolerance(ok)
    near = [ok.get(-cfg.robust_step), ok.get(cfg.robust_step)]
    robust = True if (lo <= -cfg.robust_step and hi >= cfg.robust_step) else (None if None in near else False)
    eff = 0.0
    for _, q in rows.values():
        for fl, x in q.items():
            if x is not None and base_p95.get(fl):
                eff = max(eff, abs(x / base_p95[fl] - 1))
    return SensChar(char, rows, (lo, hi), robust, eff)


@dataclass
class Border:
    rejected: object                # наибольшее значение ниже границы без выполнения требований
    accepted: object                # наименьшее значение, начиная с которого все точки допустимы
    requirement: object             # требование с запасом, округлённое вверх до шага перебора


def border_scan(rows, cfg):
    """Правило 6.4: граница допустимости по перебору значений характеристики и требование с запасом."""
    rows = sorted(rows, key=lambda r: r[0])
    i = len(rows)
    while i > 0 and rows[i - 1][1] is True:
        i -= 1
    if i == len(rows):
        return Border(None, None, None)
    acc = rows[i][0]
    req = round(math.ceil(acc * (1 + cfg.margin) / cfg.scan_step - 1e-9) * cfg.scan_step, 10)
    return Border(rows[i - 1][0] if i > 0 else None, acc, req)


def infer_by_monotonicity(unchecked, rejected, cfg):
    """Вывод о непроверенных точках при допущении: доля опозданий не возрастает с ростом
    характеристики cfg.monotone_char, а остальные характеристики на приёмку не влияют."""
    c = cfg.monotone_char
    vr = max((p.get(c) for p in rejected if p.get(c) is not None), default=None)
    out = []
    for p in unchecked:
        v = p.get(c)
        if vr is None or v is None:
            out.append((p, None, "нет отклонённых точек для сравнения"))
        elif v <= vr:
            out.append((p, False, f"{c}={v:g} ≤ {vr:g} (отклонённая точка) → недопустима"))
        elif v * (1 - cfg.robust_step) <= vr:
            out.append((p, False, f"{c}·(1-{cfg.robust_step:g})={v * (1 - cfg.robust_step):.3f} ≤ {vr:g} → неустойчива"))
        else:
            out.append((p, None, "вывод невозможен"))
    return out


def precision(exp, cfg, flows=("P", "S")):
    """Условие этапа 3 (справочно): относительная полуширина ДИ среднего p95 по репликациям."""
    out = {}
    for fl in flows:
        if exp.replications:
            xs = [p95(r, fl, cfg)[0] for r in exp.replications]
            if None in xs or len(xs) < 2:
                continue
            m, hw, _ = mean_ci(xs, cfg.alpha, cfg.ci_two_sided_norm)
        elif exp.summary and f"p95_{fl}" in exp.summary.stats and exp.summary.stats[f"p95_{fl}"].hw is not None:
            st = exp.summary.stats[f"p95_{fl}"]
            m, hw = st.mean, st.hw
        else:
            continue
        out[fl] = hw / m if m else math.inf
    return out
