"""Планы применения методики: план ВКР (демонстрационные логи AnyLogic), план по имеющимся данным
(derive_plan — для любых логов) и эталонная модель."""
from .contract import Point
from .pipeline import Plan

RANGES = {"speed": (1.0, 2.0), "accel": (0.5, 3.0), "decel": (0.5, 3.0), "turn_rate": (0.6, 3.0)}
V_GRID = [1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]


def thesis_plan():
    """План, соответствующий экспериментам главы 3 (раздел 3.8)."""
    return Plan(
        base_point=Point.make(9, speed=1.0, accel=0.5, decel=0.5, turn_rate=0.6),
        ranges=RANGES, n_range=(4, 6), scans={"speed": V_GRID}, scan_alt_series="scan-alt",
        extra_candidates=[(Point.make(4, speed=1.972, accel=0.5, decel=2.804, turn_rate=2.693),
                           "решение по среднему времени (до перехода на p95), раздел 3.8")],
        supplementary=[(Point.make(5, speed=1.9, accel=0.54, decel=2.3, turn_rate=1.93), "check",
                        "5 AGV с характеристиками кандидата 4 AGV")],
        supplementary_sens=[(Point.make(5, speed=1.972, accel=0.5, decel=2.804, turn_rate=2.693),
                             "чувствительность 5 AGV вокруг решения по среднему")],
        e0=13.956,
        expert={"1": "склад ЭТ (кольцевая планировка), 2 конвейера по 150 с (≈48 коробок/ч), режим стационарный",
                "3": "модель WH_AGV U15 (AnyLogic MHL): прогрев 3400 с, окно 14 600 с, зарядка N_CHG=⌈k·N⌉+1",
                "4": "V 1,0–2,0 м/с; a, d 0,5–3,0 м/с²; ω 0,6–3,0 рад/с (табл. 2, ANSI/ITSDF B56.5); N 4–6",
                "7": "выполнена в части логики, устойчивости и баланса (раздел 3.7); данные склада — нет"})


def reference_plan():
    """План для эталонной модели (те же диапазоны; другая модель — другие числа)."""
    return Plan(
        base_point=Point.make(9, speed=1.0, accel=0.5, decel=0.5, turn_rate=0.6),
        ranges=RANGES, n_range=(3, 9), scans={"speed": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]},
        expert={"1": "те же поток и окно, что в модели AnyLogic (2×150 с; отгрузка — пуассоновский поток 1/75 с)",
                "3": "эталонная ДСМ без конфликтов на путях (см. adapters/refsim.py)",
                "4": "диапазоны как в модели AnyLogic; N 3–9 (верхняя граница = N базы)",
                "7": "не выполнялась: модель демонстрационная"})


THESIS_EXPERT = {
    "1": "склад ЭТ (кольцевая планировка), 2 конвейера по 150 с (≈48 коробок/ч), режим стационарный",
    "3": "модель WH_AGV U15 (AnyLogic MHL): прогрев 3400 с, окно 14 600 с, зарядка N_CHG=⌈k·N⌉+1",
    "7": "выполнена в части логики, устойчивости и баланса (раздел 3.7); данные склада — нет"}


def derive_plan(adapter, cfg=None, ranges=None):
    """План по имеющимся данным (вместо зашитого плана ВКР).

    Из данных берутся: базовая точка (серия base), диапазон N (запуски оптимизатора), сетка перебора
    (серии scan/scan-alt: характеристика, меняющаяся между точками), дополнительные кандидаты (центры серий
    Sensitivity и проверочные прогоны, не совпадающие с итогом оптимизатора), справочные прогоны и e0
    (E0_REF в логах, если он один). Экспертные входы этапов 1, 3, 4, 7 — как в ВКР (диапазоны — RANGES)."""
    from .config import MethodConfig
    cfg = cfg or MethodConfig()
    ranges = dict(ranges or RANGES)
    exps, runs = adapter.inventory()
    bases = [e for e in exps if e.series == "base"]
    if not bases:
        raise ValueError("в данных нет базовой серии (лог с блоком «[R] BasePoint …»): норматив этапа 2 не "
                         "вычисляется. Недостающий эксперимент: BasePoint — база (N базы, характеристики на нижних "
                         "границах диапазонов), 10 независимых репликаций, с выгрузкой сырых времён (raw_times.csv)")
    base_point = bases[-1].actual_point.drop("chargers")

    def rng(r):
        if r.n_range:
            return r.n_range
        ns = [e.point.n_agv for e in r.evaluations]
        return (min(ns), max(ns)) if ns else None
    wide = [rng(r) for r in runs if rng(r) and rng(r)[0] != rng(r)[1]]
    fixed = [rng(r) for r in runs if rng(r) and rng(r)[0] == rng(r)[1]]
    pts = [e.actual_point for e in exps if e.series in ("check", "sensitivity", "scan", "scan-alt")]
    if wide:
        n_range = wide[-1]
    elif fixed:
        n_range = (min(a for a, _ in fixed), max(b for _, b in fixed))
    elif pts:
        n_range = (min(p.n_agv for p in pts), max(p.n_agv for p in pts))
    else:
        n_range = (base_point.n_agv, base_point.n_agv)

    scans, alt = {}, None
    for series in ("scan", "scan-alt"):
        sp = [e.actual_point for e in exps if e.series == series]
        for ch in ("speed", "accel", "decel", "turn_rate"):
            vals = sorted({round(p.get(ch), 6) for p in sp if p.get(ch) is not None})
            if len(vals) > 1 and ch not in scans:
                scans[ch] = vals
        if series == "scan-alt" and sp:
            alt = "scan-alt"
    scan_series = "scan"
    if alt and not any(e.series == "scan" for e in exps):
        scan_series, alt = "scan-alt", None   # единственная серия перебора (nChg авто) — основная

    bests = [r.declared_best for r in runs if r.declared_best is not None]

    def twin(p, pool):
        return any(p.drop("chargers").max_rel_dev(q.drop("chargers")) <= cfg.check_point_rtol for q in pool)
    centers, checks = [], []
    for e in exps:
        p = e.actual_point.drop("chargers")
        if p.n_agv == base_point.n_agv and p.max_rel_dev(base_point) < 1e-9:
            continue
        if e.series == "sensitivity" and "центр серии Sensitivity" in e.notes and not twin(p, bests + centers):
            centers.append(p)
        elif e.series == "check" and not twin(p, bests + [q for q, _ in checks]):
            checks.append((p, e.source))
    extra = [(p, "центр серии Sensitivity (точка, выбранная экспериментатором)") for p in centers] + \
            [(p, f"проверочный прогон {src}") for p, src in checks if not twin(p, centers)]
    e0s = sorted({x for f in getattr(adapter, "files", []) for x in f.get("e0_ref", [])})
    rtxt = "; ".join(f"{k} {a:g}–{b:g}" for k, (a, b) in ranges.items())
    return Plan(
        base_point=base_point, ranges=ranges, n_range=tuple(n_range), scans=scans, scan_alt_series=alt,
        extra_candidates=sorted(extra, key=lambda x: x[0].n_agv),
        supplementary=[(p, "check", f"проверочный прогон {src}") for p, src in checks],
        supplementary_sens=[(p, f"чувствительность вокруг {p.label()}") for p in centers],
        e0=e0s[0] if len(e0s) == 1 else None,
        expert={**THESIS_EXPERT,
                "4": f"{rtxt} (табл. 2, ANSI/ITSDF B56.5); N {n_range[0]}–{n_range[1]} — по запускам оптимизатора в данных"},
        scan_series=scan_series, combined_check=True, derived=True)
