"""Этап 8. Таблица технических требований по принятым результатам этапов 5–6."""
import csv
import io
import math

from ..contract import CHARACTERISTICS, CHAR_RU, FLOWS


def _n(x, d=3):
    return f"{x:.{d}f}".rstrip("0").rstrip(".").replace(".", ",")


def _lowest_accepted(sol, ch, sc):
    """Наименьшее значение характеристики в непрерывном допуске чувствительности (все шаги до него допустимы)."""
    c = sol.point.get(ch)
    return None if c is None else c * (1 + sc.tol[0])


def minimums(sol, cfg):
    """Минимальное требование по каждой характеристике (число) или None, если оно не определено:
    по перебору (граница с запасом) либо, для не влияющих на KPI, — не ниже границы диапазона этапа 4
    и наименьшего проверенного значения. Влияющая характеристика без границы перебора — None."""
    out = {}
    for ch, sc in sol.sens.items():
        if ch in sol.scans and sol.scans[ch].requirement is not None:
            out[ch] = sol.scans[ch].requirement
        elif sc.effect > cfg.influence_rel:
            out[ch] = None
        else:
            lo_r = sol.ranges.get(ch, (None, None))[0]
            lo_t = sol.tested_range.get(ch, (None, None))[0]
            out[ch] = max((x for x in (lo_r, lo_t) if x is not None), default=None)
    return out


def requirements(sol, cfg):
    """sol — итог алгоритма (см. pipeline.Solution). Возвращает строки таблицы требований."""
    rows = [{"param": "Размер парка", "unit": "шт.", "target": str(sol.point.n_agv),
             "requirement": f"{sol.point.n_agv} AGV",
             "basis": f"этапы 5–6: кандидат {sol.candidate_source}, проверка {sol.check.source}; "
                      f"N-1 = {sol.point.n_agv - 1}: {sol.minimality}"}]
    for ch, sc in sol.sens.items():
        unit = CHARACTERISTICS[ch]
        lo_t, hi_t = sol.tested_range.get(ch, (None, None))
        target = sol.point.get(ch)
        tol = f"допуск {sc.tol[0]:+.0%}…{sc.tol[1]:+.0%}"
        if ch in sol.scans and sol.scans[ch].requirement is not None:
            b = sol.scans[ch]
            req = f"не менее {_n(b.requirement, 2)}"
            basis = (f"перебор: граница ({_n(b.rejected, 2)}; {_n(b.accepted, 2)}], запас {cfg.margin:.0%}, "
                     f"округление вверх до шага {_n(cfg.scan_step, 2)}; {tol}")
        elif sc.effect > cfg.influence_rel and getattr(sol, "strict_scan", False):
            low = _lowest_accepted(sol, ch, sc)
            est = None if low is None else math.ceil(low * (1 + cfg.margin) / cfg.scan_step - 1e-9) * cfg.scan_step
            req = "не определено перебором" + ("" if est is None else f" (оценка сверху: не менее {_n(est, 2)})")
            basis = (f"влияет на KPI (изменение p95 до {sc.effect:.0%}), перебора в данных нет: граница допустимости "
                     f"не найдена, все проверенные значения от {_n(low, 3)} допустимы; оценка сверху — "
                     f"{_n(low, 3)}·(1+{cfg.margin:.0%}) с округлением вверх до шага {_n(cfg.scan_step, 2)}; {tol}")
        else:
            lo_r = sol.ranges.get(ch, (None, None))[0]
            floor = max((x for x in (lo_r, lo_t) if x is not None), default=None)
            req = "не определено" if floor is None else f"не менее {_n(floor, 2)}"
            rng = "—" if lo_t is None else f"{_n(lo_t, 2)}–{_n(hi_t, 2)}"
            basis = (f"в проверенном диапазоне {rng} на выполнение требований не влияет "
                     f"(изменение p95 ≤ {sc.effect:.0%}); требование — не ниже границы диапазона этапа 4 "
                     f"и наименьшего проверенного значения; {tol}")
        rows.append({"param": CHAR_RU[ch], "unit": unit, "target": _n(target), "requirement": req, "basis": basis})
    if sol.point.get("chargers") or sol.check.actual_point.get("chargers"):
        k = sol.point.get("chargers") or sol.check.actual_point.get("chargers")
        rows.append({"param": CHAR_RU["chargers"], "unit": "шт.", "target": _n(k), "requirement": _n(k),
                     "basis": "по расчёту модели в проверочном прогоне"})
    lvl = "; ".join(f"не менее {1 - cfg.late_max_accept:.0%} операций «{FLOWS[f]}» не дольше {_n(T, 0)} с"
                    for f, T in sol.norms.items())
    rows.append({"param": "Уровень обслуживания", "unit": "—", "target": "—",
                 "requirement": f"{lvl}; необслуженный поток ≤ {cfg.backlog_max:.0%}",
                 "basis": f"этап 2; доля опозданий по агрегату {cfg.n_reps_check} репликаций, "
                          f"верх. граница ДИ ≤ {cfg.late_max_accept:.0%}"
                          + (f"; {sol.norms_note}" if getattr(sol, "norms_note", "") else "")})
    return rows


def to_markdown(rows):
    out = ["| Параметр | Ед. | Целевое значение | Требование | Основание |", "|---|---|---|---|---|"]
    out += [f"| {r['param']} | {r['unit']} | {r['target']} | {r['requirement']} | {r['basis']} |" for r in rows]
    return "\n".join(out)


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["param", "unit", "target", "requirement", "basis"], delimiter=";")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
