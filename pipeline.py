"""Алгоритм 1: методика определения технических характеристик AGV (этапы 1–8).

Драйвер связывает правила ядра (agvmethod.core) с любым адаптером среды моделирования
и подключаемым оптимизатором. Решения зависят только от данных контракта и MethodConfig.
"""
import math
from dataclasses import dataclass, field

from .contract import FLOWS, NotAvailable
from .core import stage8
from .core.stage2 import norms_from_base, energy_ref
from .core.stage5 import validate_run, validate_check, norms_in_effect
from .core.stage6 import (accept, analyze_char, border_scan, infer_by_monotonicity, point_p95, precision, all3)
from .core.stats import round_half_up
from .core.trace import Trace


@dataclass
class Plan:
    """Входные данные этапов 1, 3, 4 (экспертные) и план экспериментов этапа 6."""
    base_point: object
    ranges: dict                               # характеристика -> (min, max), этап 4
    n_range: tuple                             # диапазон N для оптимизатора (этап 4)
    sens_chars: tuple = ("speed", "accel", "decel", "turn_rate")
    scans: dict = field(default_factory=dict)  # характеристика -> сетка значений перебора
    scan_alt_series: str | None = None         # дополнительная серия перебора для сверки
    extra_candidates: list = field(default_factory=list)   # (Point, происхождение)
    supplementary: list = field(default_factory=list)      # (Point, серия, подпись) — справочно
    supplementary_sens: list = field(default_factory=list)  # (Point, подпись) — справочно
    e0: float | None = None
    expert: dict = field(default_factory=dict)  # этап -> описание выполненной экспертной работы
    # нормативы: None — этап 2 по базе; dict {"P": T, "S": T} — заданы явно (этап 2 выполнен ранее)
    norms: dict | None = None
    # auto — по базе; если сама база выполнена при уже заданных нормативах и те же нормативы применены
    # во всех прогонах, решения принимаются при них (пересчёт по базе — справочно); base — строго по базе
    norms_policy: str = "auto"
    scan_series: str = "scan"                  # серия основного перебора
    combined_check: bool = False               # искать совместную проверку минимальных требований (8.2)
    derived: bool = False                      # план построен по данным (plans.derive_plan)


@dataclass
class Solution:
    point: object
    candidate_source: str
    check: object
    verdict: object
    sens: dict
    scans: dict
    norms: dict
    minimality: str
    tested_range: dict
    ranges: dict
    norms_note: str = ""
    strict_scan: bool = False                  # влияющая характеристика без перебора — требование не определено


@dataclass
class Result:
    trace: Trace
    norms2: dict
    solution: Solution | None
    requirements: list
    missing: list = field(default_factory=list)   # чего не хватает в данных для полного решения (и каким опытом)

    def summary(self):
        """Краткий итог: решение (или его отсутствие) и недостающие данные."""
        if self.solution is None:
            out = ["Итог: РЕШЕНИЕ НЕ НАЙДЕНО."]
        else:
            s = self.solution
            req = {r["param"]: r["requirement"] for r in self.requirements}
            out = [f"Итог: {s.point.n_agv} AGV; точка {s.point.label()}; проверка {s.check.source}; "
                   f"нормативы T95 " + "/".join(f"{v:g}" for v in s.norms.values()) + " с; "
                   + "; ".join(f"{k}: {v}" for k, v in req.items() if k not in ("Размер парка", "Уровень обслуживания"))]
        if self.missing:
            out.append("Не хватает данных (решение неполное):" if self.solution else "Причины и недостающие данные:")
            out += [f"  - {m}" for m in self.missing]
        elif self.solution is not None:
            out.append("Все шаги методики выполнены по имеющимся данным.")
        return "\n".join(out)


def _fmt(x, d=1):
    return "—" if x is None else f"{x:.{d}f}"


def _word(v):
    """Вердикт для протокола; для «не определено» — с причинами (Verdict.reasons)."""
    return v.word + (" (" + "; ".join(v.reasons) + ")" if v.accepted is None and v.reasons else "")


def effective_norms(exp, norms2, cfg):
    src = exp.replications[0].applied if exp.replications else (exp.summary.applied if exp.summary else {})
    return norms_in_effect(src, norms2, cfg)


def run_methodology(adapter, optimizer, plan, cfg):
    tr = Trace()
    for st in ("1", "3", "4"):
        if st in plan.expert:
            tr.add(st, "экспертный этап (вне алгоритма)", plan.expert[st], "принято как входные данные")
    rng = "; ".join(f"{k} ∈ [{a:g}; {b:g}]" for k, (a, b) in plan.ranges.items())
    tr.add(4, "4.1 диапазоны и N", f"{rng}; N ∈ [{plan.n_range[0]}; {plan.n_range[1]}], N базы = {plan.base_point.n_agv}",
           "верхняя граница N в оптимизации меньше N базы — отступление от условия этапа 4"
           if plan.n_range[1] < plan.base_point.n_agv else "условие этапа 4 выполнено")

    # ---------------- этап 2: нормативы по базовому сценарию
    base = adapter.run(plan.base_point, cfg.n_reps_check, "independent", series="base")
    if not base.replications:
        raise ValueError(f"база {plan.base_point.label()} ({base.source}): нет данных по репликациям "
                         f"(уровень {base.level}); норматив этапа 2 требует уровня R или A")
    nb = norms_from_base(base.replications, cfg)
    norms2 = {fl: n.value for fl, n in nb.items()}
    missing, norms_note = [], ""
    for fl, n in nb.items():
        tr.add(2, f"2.2 норматив T95 потока {fl} ({FLOWS[fl]})",
               f"база {plan.base_point.label()}, {len(n.p95_per_rep)} репл., уровень {base.level}; p95 по репликациям: "
               + ", ".join(_fmt(x) for x in n.p95_per_rep)
               + f"; среднее {n.mean:.2f} ± {n.hw:.2f}; верх. граница {n.upper:.2f}",
               f"T95_{fl} = {n.value:g} с" + (f" (цензурировано {n.censored})" if n.censored else ""),
               data={"kind": "norm", "flow": fl, "value": n.value, "mean": n.mean, "hw": n.hw, "upper": n.upper,
                     "p95_per_rep": list(n.p95_per_rep)})
    if base.summary and all(f"p95_{fl}" in base.summary.stats and base.summary.stats[f"p95_{fl}"].hw is not None
                            for fl in nb):
        s = base.summary.stats
        up = {fl: s[f"p95_{fl}"].mean + s[f"p95_{fl}"].hw for fl in nb}
        tr.add(2, "2.2' сверка со сводкой среды (уровень P)",
               "; ".join(f"{fl}: {s[f'p95_{fl}'].mean:.3f} ± {s[f'p95_{fl}'].hw:.3f} → верх. {up[fl]:.2f}" for fl in nb),
               "по сводке среды: " + ", ".join(f"T95_{fl} = {round_half_up(up[fl], cfg.norm_round_s):g} с" for fl in nb)
               + "; расхождение с расчётом по репликациям: "
               + ", ".join(f"{fl} {round_half_up(up[fl], cfg.norm_round_s) - norms2[fl]:+g} с" for fl in nb))
    norms_stage2 = dict(norms2)                   # этап 2 по базе (в Result); norms2 — действующие нормативы
    norms2, norms_note = _norms_policy(adapter, base, nb, norms2, plan, cfg, tr, missing)
    e_base = energy_ref(base.replications)
    e0 = plan.e0 or e_base
    if not e0:
        raise ValueError("e0 не задан планом и не вычисляется: в репликациях базы нет удельного расхода энергии")
    tr.add(2, "2.3 e0 (знаменатель энергии в J)", f"среднее по базе {_fmt(e_base, 3)} Вт·ч/ед.",
           f"e0 = {e0:.3f}" + (" (задано планом)" if plan.e0 else ""))
    pr = precision(base, cfg)
    tr.add(3, "3.x условие точности (справочно)", "отн. полуширина ДИ p95 базы: "
           + ", ".join(f"{fl} {v:.1%}" for fl, v in pr.items()),
           "выполнено" if all(v <= cfg.precision_rel for v in pr.values())
           else f"не выполнено (> {cfg.precision_rel:.0%}): требуется больше репликаций базы")

    # ---------------- аудит сохранённых прогонов (только для офлайн-адаптеров)
    if hasattr(adapter, "inventory"):
        exps, runs = adapter.inventory()
        bad = [(e, validate_check(e, norms2, cfg)) for e in exps if e.series == "check"]
        for e, iss in bad:
            if iss:
                tr.add(5, "5.1 корректность сохранённого прогона", f"{e.source}: {e.actual_point.label()}",
                       "НЕКОРРЕКТЕН, исключён: " + "; ".join(iss))

    # ---------------- этап 5: оптимизация и кандидаты
    def get_run(**kw):
        valid = []
        for run in optimizer.optimize(norms2, cfg, e0, **kw):
            ok, iss, warn = validate_run(run, norms2, cfg)
            tr.add(5, "5.1 корректность запуска оптимизатора",
                   f"{run.label} ({run.source}); оценок {len(run.evaluations)}",
                   ("корректен" if ok else "НЕКОРРЕКТЕН: " + "; ".join(iss)) + ("; замечания: " + "; ".join(warn) if warn else ""))
            if ok:
                valid.append(run)
        return _Runs(valid) if valid else None

    explored = set()                              # N, при которых был корректный запуск оптимизатора
    lo, hi = plan.n_range
    run = get_run(n_fixed=lo) if lo == hi else get_run(n_range=plan.n_range)
    cand = _cands(run, norms2, e0, cfg) if run else []
    if run:
        explored.update(run.n_values())
    N = min((c.point.n_agv for c in cand), default=plan.n_range[0])
    if plan.derived:   # проверочные прогоны при меньшем N (вне запусков оптимизатора) тоже рассматриваются
        N = min([N] + [p.n_agv for p, _ in plan.extra_candidates if p.n_agv < plan.base_point.n_agv])
    tr.add(5, "5.2 кандидаты (допустимы в каждой репликации при late ≤ "
           f"{cfg.late_max_opt:g}, по возрастанию J)", f"{run.label if run else '—'}: допустимых точек {len(cand)}",
           "; ".join(f"{c.point.label()} J={c.J:.3f}" for c in cand[:3]) + (" …" if len(cand) > 3 else "")
           + f" → начальное N = {N}")

    rejected, unchecked, accepted_pts, outcome = {}, {}, {}, {}
    solution, first = None, True
    while solution is None and N <= plan.base_point.n_agv:
        if not first:
            run = get_run(n_fixed=N)
            if run:
                explored.update(run.n_values())
            tr.add(5, f"5.3 оптимизация при фиксированном N={N}", run.label if run else "нет корректного запуска",
                   "кандидаты: " + "; ".join(c.point.label() for c in _cands(run, norms2, e0, cfg, N)) if run else "—")
        first = False
        cands = (_cands(run, norms2, e0, cfg, N) if run else []) + \
                [_extra(p, src) for p, src in plan.extra_candidates if p.n_agv == N]
        checked, skipped = [], []
        for c in cands:
            twin = next((x for x in checked if c.point.max_rel_dev(x[0]) <= cfg.check_point_rtol), None)
            if twin is not None:
                skipped.append(f"{c.point.label()}: совпадает с проверенной {twin[0].label()} → {twin[1]}")
                _count(outcome, N, "совпадает с проверенной")
                continue
            try:
                chk = adapter.run(c.point, cfg.n_reps_check, "independent", series="check")
                dev = c.point.max_rel_dev(chk.actual_point)
                if dev > cfg.check_point_rtol:
                    raise NotAvailable(f"ближайший прогон {chk.source} отклоняется на {dev:.1%}")
            except NotAvailable as ex:
                unchecked.setdefault(N, []).append(c.point)
                skipped.append(f"{c.point.label()}: не проверен ({ex})")
                _count(outcome, N, "не проверено")
                continue
            iss = validate_check(chk, norms2, cfg)
            if iss:
                unchecked.setdefault(N, []).append(c.point)
                tr.add(6, "6.1 проверка кандидата", f"{c.point.label()}: {chk.source}", "прогон некорректен: " + "; ".join(iss))
                continue
            eff = effective_norms(chk, norms2, cfg)
            v = accept(chk, eff, cfg)
            tr.add(6, "6.1 приёмка по агрегату (верх. граница ДИ доли опозданий ≤ "
                   f"{cfg.late_max_accept:g}, backlog ≤ {cfg.backlog_max:g} в каждой репл.)",
                   f"кандидат {c.point.label()} ({c.source}, J={_fmt(None if math.isnan(c.J) else c.J, 3)}); прогон {chk.source}: "
                   f"{chk.actual_point.label()} (откл. {dev:.1%}); нормативы {eff}; {v.brief()}", _word(v),
                   data=_vdata("check", chk, v, eff))
            checked.append((chk.actual_point, v.word))
            if v.accepted is not True:
                rejected.setdefault(N, []).append(chk.actual_point)
                _count(outcome, N, "отклонено при проверке")
                continue
            accepted_pts.setdefault(N, []).append(chk.actual_point)
            sens = sensitivity(adapter, c.point, chk, norms2, plan, cfg, tr, rejected, accepted_pts)
            robust = all3(sc.robust for sc in sens.values())
            tr.add(6, "6.3 устойчивость (требования при ±10 % каждой характеристики)",
                   "; ".join(f"{ch}: допуск {sc.tol[0]:+.0%}…{sc.tol[1]:+.0%}" for ch, sc in sens.items()),
                   {True: "УСТОЙЧИВО → решение принято", False: "НЕУСТОЙЧИВО → решение с этим N не принимается",
                    None: "НЕ ОПРЕДЕЛЕНО → не принимается"}[robust])
            if robust is True:
                solution = Solution(c.point, c.source, chk, v, sens, {}, eff, "", {}, plan.ranges)
                break
            _count(outcome, N, "допустимо, но неустойчиво")
        if skipped:
            tr.add(6, f"6.1 прочие кандидаты N={N} (независимой проверки нет): {len(skipped)}",
                   "; ".join(skipped[:3]) + (f"; … ещё {len(skipped) - 3}" if len(skipped) > 3 else ""),
                   "учитываются в правиле минимальности (6.5)")
        if solution is None:
            tr.add(5, "5.3 правило N + 1", f"N={N}: кандидатов {len(cands)}, принятых и устойчивых нет", f"N := {N + 1}")
            N += 1

    if solution is None:
        _diagnose(adapter, norms2, plan, cfg, accepted_pts, rejected, unchecked, missing)
        tr.add(6, "итог", "; ".join(missing), "решение не найдено в пределах N базы")
        return Result(tr, norms_stage2, None, [], missing)
    solution.norms_note, solution.strict_scan = norms_note, plan.derived
    _minimality(solution, rejected, unchecked, outcome, plan, cfg, tr, explored, missing, norms2)
    _edges(solution, plan, tr)
    _scans(adapter, solution, norms2, plan, cfg, tr, missing)
    _supplementary(adapter, solution, norms2, plan, cfg, tr, accepted_pts)
    pr = precision(solution.check, cfg)
    tr.add(3, "3.x условие точности (справочно)", f"проверочный прогон решения: "
           + ", ".join(f"{fl} {v:.1%}" for fl, v in pr.items()),
           "выполнено" if pr and all(v <= cfg.precision_rel for v in pr.values()) else "не выполнено / нет данных")
    vb = accept(base, solution.norms, cfg)
    tr.add(6, "справочно: база при нормативах решения", f"{plan.base_point.label()}: {vb.brief()}",
           _word(vb) + " (база — точка отсчёта нормативов, не кандидат)")
    N = solution.point.n_agv
    pts = accepted_pts.get(N, [])
    solution.tested_range = {}
    for ch in plan.sens_chars:
        vals = [p.get(ch) for p in pts if p.get(ch) is not None]
        solution.tested_range[ch] = (min(vals), max(vals)) if vals else (None, None)
    rows = stage8.requirements(solution, cfg)
    for r in rows:
        tr.add(8, f"8.1 требование: {r['param']}", r["basis"], r["requirement"])
    if plan.combined_check:
        _combined_check(adapter, solution, norms2, cfg, tr, missing)
    tr.add(7, "экспертный этап (вне алгоритма)", plan.expert.get("7", "верификация модели"),
           "требования этапа 8 предварительные до верификации; совместимость сред — conformance-тест")
    return Result(tr, norms_stage2, solution, rows, missing)


def _vdata(kind, exp, v, norms=None, **extra):
    """Структурированные данные записи протокола о приёмке точки (для API; в текст не попадают)."""
    d = {"kind": kind, "point": exp.actual_point.to_dict(), "source": exp.source, "level": v.level,
         "accepted": v.accepted, "backlog_ok": v.backlog_ok,
         "late": {fl: {"mean": m, "upper": u} for fl, (m, u, _) in v.flows.items()}}
    if norms is not None:
        d["norms"] = dict(norms)
    d.update(extra)
    return d


def _count(d, n, key):
    d.setdefault(n, {}).setdefault(key, 0)
    d[n][key] += 1


def _extra(point, src):
    from .core.stage5 import Candidate
    return Candidate(point, float("nan"), 0, None, src)


def sensitivity(adapter, center, chk, norms2, plan, cfg, tr, rejected, accepted_pts):
    """Правило 6.3: отклонение каждой характеристики на шаги cfg.sens_steps при фиксированном N."""
    N = center.n_agv
    try:
        b = adapter.run(center, cfg.n_reps_check, "independent", series="sensitivity")
    except NotAvailable:
        b = chk
    base_q = point_p95(b, cfg) if b is not None else {}
    out = {}
    for ch in plan.sens_chars:
        rows = {}
        for s in cfg.sens_steps:
            if center.get(ch) is None:
                tr.add(6, "6.3 точка чувствительности", f"{center.label()}: нет характеристики {ch}", "нет данных")
                break
            p = center.drop("chargers").replace(**{ch: round(center.get(ch) * (1 + s), 6)})
            try:
                e = adapter.run(p, cfg.n_reps_check, "independent", series="sensitivity")
            except NotAvailable:
                tr.add(6, "6.3 точка чувствительности", p.label(), "нет данных")
                continue
            v = accept(e, effective_norms(e, norms2, cfg), cfg)
            rows[s] = (v, point_p95(e, cfg))
            if v.accepted is not None:
                (accepted_pts if v.accepted else rejected).setdefault(N, []).append(e.actual_point)
            tr.add(6, f"6.3 чувствительность {ch} {s:+.0%}", f"{e.actual_point.label()}; {v.brief()}; "
                   f"p95 P/S {_fmt(rows[s][1]['P'])}/{_fmt(rows[s][1]['S'])} с", _word(v),
                   data=_vdata("sensitivity", e, v, char=ch, step=s, p95=rows[s][1]))
        out[ch] = analyze_char(ch, base_q, rows, cfg)
    return out


def _minimality(sol, rejected, unchecked, outcome, plan, cfg, tr, explored=(), missing=None, norms=None):
    """Правило 6.5: N минимально, если при N-1 нет принятой устойчивой точки (с выводом
    о непроверенных кандидатах при допущении монотонности по cfg.monotone_char)."""
    N = sol.point.n_agv
    rj, un = rejected.get(N - 1, []), unchecked.get(N - 1, [])
    c = cfg.monotone_char
    hi = plan.ranges.get(c, (None, None))[1]
    if plan.derived and (N - 1) not in explored and not un and rj and hi is not None:
        # оптимизатора при N-1 не было: проверочные прогоны N-1 закрывают правило по монотонности,
        # если отклонённая точка не ниже верхней границы диапазона c, уменьшенной на шаг устойчивости
        vr = max((p.get(c) for p in rj if p.get(c) is not None), default=None)
        need = hi * (1 - cfg.robust_step)
        if vr is not None and vr >= need - 1e-9:
            sol.minimality = (f"оптимизатора при N-1 нет; отклонённая точка N-1 с {c}={vr:g}: по монотонности все точки "
                              f"N-1 с {c} ≤ {vr:g} недопустимы, с {c} ∈ ({vr:g}; {hi:g}] — неустойчивы")
            tr.add(6, f"6.5 минимальность: N-1 = {N - 1}", f"оптимизатора при N-1 нет; отклонённых точек N-1: {len(rj)}; "
                   f"наибольшая {c} среди них {vr:g} ≥ {hi:g}·(1−{cfg.robust_step:g}) = {need:g}",
                   f"N = {N} минимально во всём диапазоне {c} ≤ {hi:g} (при допущении монотонности по {c})")
            return
    if not rj and not un and not outcome.get(N - 1) and (N - 1) not in explored or \
            (plan.derived and (N - 1) not in explored and not un):
        exp = _n1_experiment(sol, hi, c, cfg, norms)
        what = "ни запуска оптимизатора, ни проверочных прогонов" if not rj else \
            f"запуска оптимизатора нет, а отклонённые точки ({len(rj)}) не перекрывают диапазон {c} по монотонности"
        sol.minimality = f"минимальность не установлена: при N-1 = {N - 1} в данных {what}"
        tr.add(6, f"6.5 минимальность: N-1 = {N - 1}",
               f"N-1 = {N - 1}: корректных запусков оптимизатора с N-1 нет; {what}",
               f"минимальность N = {N} не установлена: нет данных N-1; недостающий опыт: {exp}")
        if missing is not None:
            missing.append(f"минимальность (правило 6.5): нет данных при N-1 = {N - 1}. Один опыт: {exp}")
        if N == plan.n_range[0]:
            tr.add(5, "5.4 N на нижней границе диапазона", f"N = {N}", "диапазон N расширить и повторить оптимизацию")
        return
    inf = infer_by_monotonicity(un, rj, cfg)
    ok = all(v is False for _, v, _ in inf)
    det = "; ".join(f"{p.label()}: {why}" for p, _, why in inf[:2]) + (f"; … ещё {len(inf) - 2} аналогично"
                                                                       if len(inf) > 2 else "")
    oc = outcome.get(N - 1, {})
    summary = ", ".join(f"{k}: {v}" for k, v in oc.items()) or "кандидатов оптимизатора нет"
    sol.minimality = f"кандидаты N-1 — {summary}" + ("; непроверенные отклонены выводом по монотонности"
                                                     if un and ok else "")
    tr.add(6, f"6.5 минимальность: N-1 = {N - 1}",
           f"кандидаты N-1 — {summary}; отклонённых точек N-1 (с чувствительностью): {len(rj)}"
           + (f"; вывод: {det}" if det else ""),
           (f"N = {N} минимально в пределах кандидатов оптимизатора"
            + (f" (при допущении монотонности по {cfg.monotone_char})" if un else ""))
           if ok or not un else f"минимальность N = {N} не доказана: есть непроверенные кандидаты N-1")
    if N == plan.n_range[0]:
        tr.add(5, "5.4 N на нижней границе диапазона", f"N = {N}", "диапазон N расширить и повторить оптимизацию")


def _edges(sol, plan, tr):
    """Условие этапа 5: значения характеристик на границе диапазона указываются в результатах."""
    edge = [f"{ch}={sol.point.get(ch):g} ({'нижняя' if abs(sol.point.get(ch) - lo) < 1e-9 else 'верхняя'})"
            for ch, (lo, hi) in plan.ranges.items()
            if sol.point.get(ch) is not None and min(abs(sol.point.get(ch) - lo), abs(sol.point.get(ch) - hi)) < 1e-9]
    tr.add(5, "5.5 характеристики на границе диапазона", sol.point.label(),
           ("на границе: " + ", ".join(edge) + " → указывается в результатах") if edge else "нет")


def _scans(adapter, sol, norms2, plan, cfg, tr, missing=None):
    """Правило 6.4: перебор характеристик, заметно влияющих на KPI (> influence_rel), и граница."""
    for ch, sc in sol.sens.items():
        if sc.effect <= cfg.influence_rel or ch not in plan.scans:
            if sc.effect > cfg.influence_rel and plan.derived:
                exp = _scan_experiment(sol, ch, sc, plan, cfg)
                tr.add(6, f"6.4 влияние {ch} на KPI", f"наибольшее изменение p95 {sc.effect:.1%} > "
                       f"{cfg.influence_rel:.0%}; серии перебора {ch} в данных нет",
                       f"граница по {ch} не определена; недостающий опыт: {exp}")
                if missing is not None:
                    missing.append(f"граница и требование по {ch} (правило 6.4): перебора нет. Один опыт: {exp}")
                continue
            tr.add(6, f"6.4 влияние {ch} на KPI", f"наибольшее изменение p95 {sc.effect:.1%}",
                   "перебор не требуется" if sc.effect <= cfg.influence_rel else "перебор не задан планом")
            continue
        for series, drop in ((plan.scan_series, ()), (plan.scan_alt_series, ("chargers",))):
            if series is None:
                continue
            rows = []
            for val in plan.scans[ch]:
                p = sol.check.actual_point.drop(*drop).replace(**{ch: val})
                try:
                    e = adapter.run(p, cfg.n_reps_check, "independent", series=series)
                except NotAvailable:
                    continue
                v = accept(e, effective_norms(e, norms2, cfg), cfg)
                rows.append((val, v.accepted))
                tr.add(6, f"6.4 перебор {ch}={val:g} ({series})", f"{e.actual_point.label()}; {v.brief()}", _word(v),
                       data=_vdata("scan", e, v, char=ch, value=val, series=series))
            b = border_scan(rows, cfg)
            tr.add(6, f"6.4 граница и требование по {ch} ({series})",
                   f"изменение p95 при ±20 %: {sc.effect:.0%}; запас {cfg.margin:.0%}, шаг {cfg.scan_step:g}",
                   f"граница ({b.rejected}; {b.accepted}] → требование ≥ {b.requirement}")
            if series == plan.scan_series:
                sol.scans[ch] = b
                if b.requirement is None and missing is not None:
                    missing.append(f"граница по {ch} (правило 6.4): в переборе ({series}) нет недопустимых значений — "
                                   f"граница ниже {min(v for v, _ in rows):g}; расширить перебор вниз")


def _supplementary(adapter, sol, norms2, plan, cfg, tr, accepted_pts):
    for p, series, label in plan.supplementary:
        try:
            e = adapter.run(p, cfg.n_reps_check, "independent", series=series)
        except NotAvailable:
            continue
        if e is sol.check:
            continue
        v = accept(e, effective_norms(e, norms2, cfg), cfg)
        if v.accepted and e.actual_point.n_agv == sol.point.n_agv:
            accepted_pts.setdefault(sol.point.n_agv, []).append(e.actual_point)
        tr.add(6, f"справочно: {label}", f"{e.source}: {e.actual_point.label()}; {v.brief()}", _word(v))
    for p, label in plan.supplementary_sens:
        if p.n_agv != sol.point.n_agv or p.max_rel_dev(sol.point.drop("chargers")) <= cfg.check_point_rtol:
            continue
        sub = Trace()
        sens = sensitivity(adapter, p, None, norms2, plan, cfg, sub, {}, accepted_pts)
        res = all3(sc.robust for sc in sens.values())
        nok = sum(1 for e in sub.entries if e.verdict == "ДОПУСТИМО")   # _word меняет только «НЕ ОПРЕДЕЛЕНО»
        tr.add(6, f"справочно: {label}", f"{p.label()}: допустимо {nok} из {len(sub.entries)} точек; допуски "
               + "; ".join(f"{ch} {sc.tol[0]:+.0%}…{sc.tol[1]:+.0%}" for ch, sc in sens.items()),
               {True: "устойчиво", False: "неустойчиво", None: "не определено"}[res])


class _Runs:
    """Несколько корректных запусков оптимизатора как один источник кандидатов (в порядке запусков)."""

    def __init__(self, runs):
        self.runs = runs
        self.label = " + ".join(r.label for r in runs)

    def n_values(self):
        return {e.point.n_agv for r in self.runs for e in r.evaluations} | \
            {n for r in self.runs if r.n_range for n in range(r.n_range[0], r.n_range[1] + 1)}


def _cands(run, norms, e0, cfg, n_agv=None):
    from .core.stage5 import candidates as one
    if isinstance(run, _Runs):
        return [c for r in run.runs for c in one(r, norms, e0, cfg, n_agv)]
    return one(run, norms, e0, cfg, n_agv)


def _fmt_norms(d):
    return "/".join(f"{v:g}" for v in d.values())


def _norms_policy(adapter, base, nb, norms2, plan, cfg, tr, missing):
    """Какие нормативы действуют: этапа 2 (по базе), заданные явно или применённые во всех прогонах.

    Возвращает (нормативы, пояснение для таблицы требований). Запись в протокол — только если нормативы
    этапа 2 не совпадают с применёнными в прогонах или заданы явно (иначе протокол не меняется)."""
    from .adapters.base import applied_norms
    tol = cfg.norm_match_tol_s
    exps = adapter.inventory()[0] if hasattr(adapter, "inventory") else [base]
    runs = adapter.inventory()[1] if hasattr(adapter, "inventory") else []
    sets = {}
    for e in exps:
        if e.series == "smoke":
            continue
        for a in applied_norms(e):
            sets.setdefault(a, []).append(e.source)
    for r in runs:
        for a in {(x.applied.get("norm_P_s"), x.applied.get("norm_S_s")) for ev in r.evaluations for x in ev.reps}:
            if a[0] and a[1] and a[0] > 0 and a[1] > 0:
                sets.setdefault(a, []).append(r.source.split(";")[0])
    est = "; ".join(f"{fl}: {n.mean:.1f} ± {n.hw:.1f} → {n.value:g} с" for fl, n in nb.items())
    others = [e for e in exps if e.series == "base" and e is not base]
    if others:
        tr.add(2, "2.1 серии базы в данных",
               f"норматив назначается по {base.source} (" + ("нормативы в прогонах не заданы — серия назначения"
                                                           if not applied_norms(base) else "повторная серия") + "); "
               + "; ".join(f"{o.source}: " + ("при T95 " + "/".join(f"{x:g}" for x in applied_norms(o)[0])
                                               if applied_norms(o) else "без нормативов") for o in others),
               "другие серии базы — справочно (сверка воспроизводимости)")
    match = lambda a: all(abs(x - norms2[fl]) <= tol for x, fl in zip(a, ("P", "S")))  # noqa: E731
    if plan.norms:
        fixed = {fl: float(plan.norms[fl]) for fl in norms2}
        tr.add(2, "2.2* нормативы заданы явно (этап 2 выполнен ранее)",
               f"заданы T95 {_fmt_norms(fixed)} с; пересчёт по базе {base.source}: {est}; в прогонах: "
               + ("; ".join(f"{a[0]:g}/{a[1]:g} ({len(v)} эксп.)" for a, v in sets.items()) or "не заданы"),
               f"решения принимаются при T95_P = {fixed['P']:g} с, T95_S = {fixed['S']:g} с")
        return fixed, f"нормативы заданы явно ({_fmt_norms(fixed)} с); пересчёт по базе в данных: {_fmt_norms(norms2)} с"
    if not sets or all(match(a) for a in sets):
        return norms2, ""
    base_set = applied_norms(base)
    only = list(sets)
    if plan.norms_policy == "auto" and len(only) == 1 and base_set == (only[0],):
        a = only[0]
        fixed = {"P": a[0], "S": a[1]}
        outside = [f"{fl}: {fixed[fl]:g} вне ДИ [{n.mean - n.hw:.0f}; {n.upper:.0f}]" for fl, n in nb.items()
                   if not n.mean - n.hw - tol <= fixed[fl] <= n.upper + tol]
        tr.add(2, "2.2* нормативы, действующие в данных",
               f"база {base.source} выполнена при уже заданных T95 {a[0]:g}/{a[1]:g} с (повторная серия базы; серия, по "
               f"которой они назначены, в данных отсутствует); те же нормативы во всех экспериментах с нормативами "
               f"({sum(len(v) for v in sets.values())}); пересчёт по этой базе (справочно): {est}; расхождение "
               + ", ".join(f"{fl} {norms2[fl] - fixed[fl]:+g} с" for fl in norms2)
               + ("; " + "; ".join(outside) if outside else ""),
               f"решения принимаются при T95_P = {a[0]:g} с, T95_S = {a[1]:g} с (применённых во всех прогонах); "
               "строгий режим — --norms base")
        note = (f"нормативы прогонов {a[0]:g}/{a[1]:g} с (база в данных — повторная серия при этих нормативах; "
                f"пересчёт по ней {_fmt_norms(norms2)} с — справочно)")
        missing.append(f"воспроизводимость норматива: пересчёт по повторной серии базы даёт {_fmt_norms(norms2)} с "
                       f"вместо {a[0]:g}/{a[1]:g} с" + (" (" + "; ".join(outside) + ")" if outside else "")
                       + ". Решения приняты при нормативах прогонов; для строгой проверки этапа 2 — серия базы, "
                       "по которой назначались нормативы (лог BasePoint без заданных T95 и raw_times), "
                       "добавленная через --data")
        return fixed, note
    mism = "; ".join(f"T95 {a[0]:g}/{a[1]:g}: {len(v)} эксп. ({', '.join(sorted(set(v))[:3])})" for a, v in sets.items()
                     if not match(a))
    tr.add(2, "2.2* нормативы этапа 2 и нормативы в прогонах",
           f"этап 2 по базе {base.source}: T95 {_fmt_norms(norms2)} с; в прогонах иные: {mism}",
           "эти прогоны будут признаны некорректными (доли опозданий посчитаны при других нормативах)")
    missing.append(f"нормативы: этап 2 по базе {base.source} даёт {_fmt_norms(norms2)} с, а прогоны выполнены при "
                   f"других ({mism}). Если нормативы утверждены ранее — укажите их (--norms P=…,S=…) или добавьте "
                   f"через --data серию базы, по которой они назначены")
    return norms2, ""


def _n1_experiment(sol, hi, c, cfg, norms):
    """Один опыт, закрывающий правило 6.5 для N-1 при допущении монотонности по c."""
    N = sol.point.n_agv
    nt = "" if not norms else f" при T95 {_fmt_norms(norms)} с"
    if hi is None or sol.point.get(c) is None:
        return (f"оптимизация при фиксированном N = {N - 1} и проверка её итога (BestCheck, "
                f"{cfg.n_reps_check} независимых репликаций{nt})")
    v = round(hi * (1 - cfg.robust_step), 6)
    p = sol.point.drop("chargers").replace(n_agv=N - 1, **{c: v})
    return (f"BestCheck {N - 1} AGV в точке {p.label()} ({c} = верхняя граница {hi:g}·(1−{cfg.robust_step:g})), "
            f"{cfg.n_reps_check} независимых репликаций{nt}: при НЕДОПУСТИМО все точки {N - 1} AGV с {c} ≤ {hi:g} "
            f"отклоняются правилом монотонности (≤ {v:g} — недопустимы, выше — неустойчивы) и N = {N} минимально")


def _scan_experiment(sol, ch, sc, plan, cfg):
    lo = plan.ranges.get(ch, (None, None))[0]
    ok = [s for s, (v, _) in sc.rows.items() if v.accepted is True and s < 0]
    low = sol.point.get(ch) * (1 + min(ok)) if ok else sol.point.get(ch)
    top = math.floor(low / cfg.scan_step + 1e-9) * cfg.scan_step
    start = lo if lo is not None else top - 5 * cfg.scan_step
    return (f"перебор {ch} от {start:g} до {top:g} с шагом {cfg.scan_step:g} при N = {sol.point.n_agv}, "
            f"остальные характеристики как в решении, {cfg.n_reps_check} независимых репликаций в точке "
            f"(проверено допустимым наименьшее {low:.4g})")


def _combined_check(adapter, sol, norms2, cfg, tr, missing):
    """8.2: совместная проверка минимальных требований — прогон при N решения, где все характеристики
    одновременно на своих минимальных требованиях (этап 8). Ищется среди проверочных прогонов данных."""
    mins = stage8.minimums(sol, cfg)
    known = {ch: v for ch, v in mins.items() if v is not None}
    unknown = [ch for ch, v in mins.items() if v is None]
    exps = adapter.inventory()[0] if hasattr(adapter, "inventory") else []
    found = []
    for e in exps:
        p = e.actual_point
        if e.series != "check" or p.n_agv != sol.point.n_agv:
            continue
        if all(p.get(ch) is not None and abs(p.get(ch) - v) <= cfg.check_point_rtol * max(abs(v), 1e-12)
               for ch, v in known.items()):
            found.append(e)
    req = ", ".join(f"{ch} ≥ {v:g}" for ch, v in known.items()) + \
        ("; не определены: " + ", ".join(unknown) if unknown else "")
    if not found:
        p = sol.point.drop("chargers").replace(**known)
        exp = (f"BestCheck {p.label()} (все характеристики на минимальных требованиях), {cfg.n_reps_check} "
               f"независимых репликаций при T95 {_fmt_norms(norms2)} с")
        tr.add(8, "8.2 совместная проверка минимальных требований", f"N = {sol.point.n_agv}; {req}",
               f"нет прогона в данных; недостающий опыт: {exp}")
        missing.append(f"совместная проверка минимальных требований (8.2): нет прогона. Один опыт: {exp}")
        return
    e = found[-1]
    v = accept(e, effective_norms(e, norms2, cfg), cfg)
    tr.add(8, "8.2 совместная проверка минимальных требований",
           f"N = {sol.point.n_agv}; {req}; прогон {e.source}: {e.actual_point.label()}; {v.brief()}",
           _word(v) + ((" — требования этапа 8 подтверждены совместно" if not unknown else
                        f" — совместно при {', '.join(f'{ch}={e.actual_point.get(ch):g}' for ch in unknown)} "
                        f"(требование по {', '.join(unknown)} не определено)") if v.accepted else
                       " — минимальные значения вместе не обеспечивают требований" if v.accepted is False else ""),
           data=_vdata("combined", e, v, norms2))
    if v.accepted is not True:
        missing.append(f"совместная проверка минимальных требований (8.2): {_word(v)} ({e.source})")


def _diagnose(adapter, norms2, plan, cfg, accepted_pts, rejected, unchecked, missing):
    """Почему решения нет: перечень причин и недостающих опытов (дополняет missing)."""
    if not hasattr(adapter, "inventory"):
        return
    exps, runs = adapter.inventory()
    checks = [e for e in exps if e.series in ("check", "sensitivity")]
    if not runs and not checks:
        missing.append("в данных нет ни запусков оптимизатора, ни проверочных прогонов (этапы 5–6)")
    if any(m.startswith("нормативы:") for m in missing):
        return                     # причина — несовпадение нормативов: прогоны исключены как некорректные
    for n, pts in sorted(accepted_pts.items()):
        missing.append(f"N = {n}: допустимые точки есть ({len(pts)}), но устойчивость (±{cfg.robust_step:.0%} по каждой "
                       f"характеристике) не подтверждена — нужна серия Sensitivity вокруг допустимой точки")
    if not accepted_pts:
        missing.append("ни одна точка не принята по агрегату: нужен проверочный прогон (BestCheck, "
                       f"{cfg.n_reps_check} независимых репликаций) кандидата оптимизатора")
