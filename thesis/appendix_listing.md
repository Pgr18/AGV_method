# Листинги для приложения

Рекомендуемый состав приложения (≈ 4–5 страниц моноширинным шрифтом 9–10 pt). Печатаются функции ядра, реализующие правила этапов, интерфейс адаптера и контракт; драйвер `pipeline.py`, адаптеры AnyLogic и эталонной модели, CLI и тесты в приложение не включаются (на них достаточно ссылки и алгоритма 1). Дополнительно в приложение — фрагмент протокола решений (`trace_anylogic.txt`, этапы 2, 5, 6.1, 6.3 для 4 и 5 AGV, 6.4–6.5 и таблица этапа 8; ≈ 1,5 страницы).

| № | Файл | Что печатать | Строк |
|---|---|---|---|
| П.1 | `agvmethod/contract.py` | `FlowResult`, `ReplicationResult` | 38 |
| П.2 | `agvmethod/adapters/base.py` | `Capabilities`, `SimulatorAdapter` | 21 |
| П.3 | `agvmethod/core/stats.py` | `mean_ci`, `round_half_up`, `upper_bound_from_mean` | 27 |
| П.4 | `agvmethod/core/stage2.py` | `late_counts`, `p95`, `norms_from_base` | 48 |
| П.5 | `agvmethod/core/stage5.py` | `validate_run`, `candidates` | 30 |
| П.6 | `agvmethod/core/stage6.py` | `accept`, `tolerance`, `analyze_char`, `border_scan`, `infer_by_monotonicity` | 101 |
| П.7 | `agvmethod/conformance.py` | `conformance` | 21 |
| | | **Итого** | **288** |

## Листинг П.1. Контракт данных: результаты потока и репликации (уровни R и A) (`agvmethod/contract.py`)

```python
@dataclass
class FlowResult:
    """Итоги одного потока в одной репликации."""
    arr: list | None = None        # R: моменты поступления операций окна, с
    done: list | None = None       # R: моменты завершения, с (None — не завершена к t_end)
    late_n: int | None = None      # A: число опоздавших в когорте (рассчитано средой)
    cohort_n: int | None = None    # A: размер когорты
    late_norm_s: float | None = None  # норматив, при котором среда считала late_n, с
    p95_s: float | None = None     # A: оценка p95 по когорте [t0; t_end - 600 с], с
    p95_censored: bool = False     # True — оценка является нижней границей
    backlog: float | None = None   # доля необслуженного потока (прирост незавершённых / поступившие)
    offered: int | None = None     # число поступивших в окне
    mean_all_s: float | None = None


@dataclass
class ReplicationResult:
    point: Point
    rep: int
    seed: int | None
    seed_policy: str               # independent | crn | unknown
    t_warmup_s: float
    t_end_s: float
    flows: dict                    # {"P": FlowResult, "S": FlowResult}
    util: float | None = None      # загрузка парка, доля
    energy_wh_per_unit: float | None = None
    objective: float | None = None  # J, если его считала среда (оптимизатор)
    applied: dict = field(default_factory=dict)  # параметры, применённые в среде (norm_P_s, norm_S_s, late_max, delta)
    sim_feasible: bool | None = None  # собственный вердикт среды (только для сверки)

    def fingerprint(self):
        """Отпечаток результатов: совпадение отпечатков = одинаковые репликации."""
        vals = [self.util, self.energy_wh_per_unit]
        for f in sorted(self.flows):
            fr = self.flows[f]
            vals += [fr.p95_s, fr.backlog, fr.mean_all_s, fr.late_n,
                     None if fr.done is None else tuple(fr.done)]
        return tuple(round(v, 9) if isinstance(v, float) else v for v in vals)
```

## Листинг П.2. Интерфейс адаптера среды моделирования (`agvmethod/adapters/base.py`)

```python
@dataclass(frozen=True)
class Capabilities:
    name: str
    offline: bool                       # True — результаты берутся из сохранённых данных
    max_model_time_s: float | None = None
    max_opt_iterations: int | None = None
    max_opt_params: int | None = None
    data_levels: str = "R"              # какие уровни контракта выдаёт адаптер
    note: str = ""


@runtime_checkable
class SimulatorAdapter(Protocol):
    capabilities: Capabilities

    def run(self, point, n_reps, seed_policy, series=None) -> ExperimentResult:
        """Выполнить (или найти) n_reps репликаций точки point.

        seed_policy: "independent" — независимые случайные начальные значения (проверка, этап 6);
        "crn" — общие случайные числа (оптимизация, этап 5). series — назначение прогона
        (base / check / sensitivity / scan); среда моделирования может его игнорировать."""
```

## Листинг П.3. Статистика: верхняя граница ДИ; округление норматива; оценка сверху для сводок без полуширины (`agvmethod/core/stats.py`)

```python
def mean_ci(xs, alpha=0.05, two_sided=True):
    """(среднее, полуширина ДИ, верхняя граница) по значениям репликаций."""
    n = len(xs)
    if n == 0 or any(x is None for x in xs):
        raise ValueError(f"нужны значения всех репликаций, получено: {list(xs)}")
    m = sum(xs) / n
    if n < 2:
        return m, math.inf, math.inf
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    hw = t_quantile(n, alpha, two_sided) * s / math.sqrt(n)
    return m, hw, m + hw


def round_half_up(x, step=1.0):
    """Округление к ближайшему кратному step, половина — вверх (round() Python округляет к чётному)."""
    return math.floor(x / step + 0.5) * step


def upper_bound_from_mean(m, n, cap, alpha=0.05, two_sided=True):
    """Верхняя граница ДИ доли при известных только среднем m и границе значений [0; cap].

    Худший случай дисперсии: s² ≤ n·m·(cap - m)/(n - 1) ⇒ hw ≤ t·√(m·(cap - m)/(n - 1)).
    Используется для сводок уровня S (без полуширины)."""
    if m <= 0:
        return 0.0
    return m + t_quantile(n, alpha, two_sided) * math.sqrt(max(m * (cap - m), 0.0) / (n - 1))
```

## Листинг П.4. Этап 2: доля опозданий по когорте, p95, нормативы по базовому сценарию (`agvmethod/core/stage2.py`)

```python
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
```

## Листинг П.5. Этап 5: корректность запуска оптимизатора и правило кандидатов (`agvmethod/core/stage5.py`)

```python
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
```

## Листинг П.6. Этап 6: приёмка по агрегату, допуск и устойчивость, граница перебора, вывод о непроверенных точках (`agvmethod/core/stage6.py`)

```python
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
```

## Листинг П.7. Условие взаимозаменяемости сред (conformance-тест) (`agvmethod/conformance.py`)

```python
def conformance(exp_a, exp_b, norms, cfg, margins=MARGINS):
    a, b = per_rep(exp_a, norms, cfg), per_rep(exp_b, norms, cfg)
    rows = []
    for m, (kind, tol) in margins.items():
        xa, xb = a[m], b[m]
        if None in xa or None in xb or len(xa) < 2 or len(xb) < 2:
            raise ValueError(f"conformance: показатель {m} не рассчитан во всех репликациях (нужно ≥ 2 на среду)")
        ma, mb = sum(xa) / len(xa), sum(xb) / len(xb)
        margin = tol * ma if kind == "rel" else tol
        d, p_eq, p_t = tost(xa, xb, margin)
        _, se, df = welch(xa, xb)
        tq = float(_t.ppf(1 - cfg.alpha, df)) if se > 0 else 0.0
        lo, hi = d - tq * se, d + tq * se
        status = "эквивалентно" if -margin < lo and hi < margin else (
            "различается" if lo > margin or hi < -margin else "не определено")
        sp2 = (sum((x - ma) ** 2 for x in xa) / (len(xa) - 1) + sum((x - mb) ** 2 for x in xb) / (len(xb) - 1)) / 2
        n_need = math.ceil(2 * (1.645 + 0.842) ** 2 * sp2 / margin ** 2) if margin > 0 else 0
        rows.append(Row(m, ma, mb, margin, p_eq, p_t, (lo, hi), status, max(n_need, 2)))
    st = {r.status for r in rows}
    verdict = "эквивалентно" if st == {"эквивалентно"} else ("различается" if "различается" in st else "не определено")
    return rows, verdict
```
